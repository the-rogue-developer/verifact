"""VeriFact HTTP API (Phase 3, M1).

    uvicorn verifact.api.app:app --host 0.0.0.0 --port 8000 --no-access-log

Behind a reverse proxy (M3, Caddy) add ``--proxy-headers --forwarded-allow-ips <proxy IP>``:
uvicorn then takes the client address from X-Forwarded-For, but only from that proxy,
so the per-IP limits see real clients and a client can't fake its address.
(--no-access-log: our own request log line replaces uvicorn's.)

Environment (secrets only ever come from here, never from git):
    VERIFACT_SERVING_CONFIG   config file (default configs/serving.yaml)
    VERIFACT_IMAGE_SET        overrides set by the Docker image (the model bundle pin)
    VERIFACT_SET              overrides, "key=value;key=value"; applied after VERIFACT_IMAGE_SET
    REDIS_URL                 verdict cache + rate-limit counters (unset: in-process)
    VERIFACT_API_KEY_HASHES   comma-separated SHA-256 hashes of trusted-client keys (optionally name=hash;
                              the key named "bot" is the Telegram bot's)
    GIT_SHA                   reported by /version (baked into the image in M2)
    HF_TOKEN, HF_HOME         private model bundle download and its cache

The check log (M4, verifact.store) is on when the store's secret files are readable (store.secrets_dir);
it writes in a background thread, so a database that is down or slow never delays a request.
Feedback (M4, PR B: POST /feedback) is on when the check log is: /verify then returns a check_id that can be
rated for 24 hours, and a vote is written at once (503 if the database can't take it).
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .. import __version__
from ..preprocess.clean import clean_text
from ..serving.loader import check_serving_config, load_serving, load_serving_config
from ..store import CheckRecord, claim_rows, open_check_log
from ..store.feedback import FeedbackStore, PendingChecks, build_record, new_check_id, pending_entry
from .cache import make_cache
from .limits import BodySizeLimit, InvalidApiKey, RateLimiter, channel_of, identify, parse_key_hashes
from .logs import configure_logging, event
from .schemas import ErrorBody, FeedbackRequest, FeedbackResponse, Health, VerifyRequest, VerifyResponse, Version
from .service import Busy, VerifyService

log = logging.getLogger("verifact.api")


def _error(status: int, detail: str, request: Request, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"detail": detail, "request_id": getattr(request.state, "request_id", None)},
                        status_code=status, headers=headers)


def env_overrides(env) -> list[str]:
    """VERIFACT_IMAGE_SET (baked into the Docker image), then VERIFACT_SET (the deployment's); later wins."""
    return [item for name in ("VERIFACT_IMAGE_SET", "VERIFACT_SET")
            for item in env.get(name, "").split(";") if item.strip()]


def create_app(config_path: str | None = None, overrides: list[str] | None = None, *, loader=None,
               env: dict | None = None, store_connect: Callable[[], object] | None = None) -> FastAPI:
    """loader(cfg) -> serving.loader.Loaded; tests pass a fake one. env defaults to os.environ.
    store_connect: opens a database connection for the check log; tests pass a fake one."""
    env = os.environ if env is None else env
    config_path = config_path or env.get("VERIFACT_SERVING_CONFIG", "configs/serving.yaml")
    # The image's own settings (the model bundle pin) first, so a deployment's VERIFACT_SET can still change them.
    overrides = list(overrides or []) + env_overrides(env)
    cfg = load_serving_config(config_path, overrides)
    check_serving_config(cfg)        # cheap; a misconfigured server never starts
    api_cfg, serving = cfg["api"], cfg["serving"]
    configure_logging(api_cfg.get("log_level", "INFO"))
    key_hashes = parse_key_hashes(env.get("VERIFACT_API_KEY_HASHES"))
    redis_url = env.get("REDIS_URL") or None
    cache = make_cache(cfg["cache"], redis_url)
    limiter = RateLimiter(api_cfg["rate_limits"], redis_url or "memory://")
    check_log = open_check_log(cfg["store"], store_connect) if cfg.get("store") else None
    feedback_cfg = cfg.get("feedback") or {}
    pending = feedback_store = feedback_limiter = None
    if check_log is not None and check_log.connect is not None and feedback_cfg.get("enabled", True):
        pending = PendingChecks(make_cache({"ttl_s": feedback_cfg["pending_ttl_s"],
                                            "memory_entries": feedback_cfg["memory_entries"],
                                            "redis_timeout_s": cfg["cache"].get("redis_timeout_s", 0.5)}, redis_url))
        feedback_store = FeedbackStore(check_log.connect, backoff_s=float(feedback_cfg["backoff_s"]))
        feedback_limiter = RateLimiter(feedback_cfg["rate_limits"], redis_url or "memory://", scope="feedback")
    loader = loader or load_serving
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    state = {"status": "loading", "error": None, "service": None, "info": {}}
    ready = threading.Event()

    def load() -> None:
        began = time.perf_counter()
        try:
            loaded = loader(cfg)
            state["service"] = VerifyService(loaded.pipeline, loaded.info, cache, serving)
            state["info"] = loaded.info
            state["status"] = "ok"
            event(log, "models_loaded", seconds=round(time.perf_counter() - began, 1),
                  backend=f"{loaded.info.get('verifier_backend')}/{loaded.info.get('reranker_backend')}",
                  threads=loaded.info.get("threads_per_request"), workers=loaded.info.get("max_concurrent_inference"),
                  cache_backend=cache.kind, passages=loaded.info.get("corpus_passages"))
        except Exception as error:  # noqa: BLE001 - report the type only; see logs.py
            state["status"], state["error"] = "failed", type(error).__name__
            event(log, "model_load_failed", logging.ERROR, error=type(error).__name__)
            if serving.get("exit_on_load_failure", True):
                logging.shutdown()
                os._exit(1)
        finally:
            ready.set()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        threading.Thread(target=load, name="verifact-load", daemon=True).start()
        if check_log is not None:
            check_log.writer.start()
        yield
        if state["service"] is not None:
            state["service"].shutdown()
        if check_log is not None:
            check_log.writer.stop()

    app = FastAPI(title="VeriFact API", version=__version__, lifespan=lifespan,
                  description="Evidence-based checking of English, Hindi and Hinglish messages. Each claim is "
                              "checked against retrieved Wikipedia evidence by a fine-tuned NLI verifier.")
    app.state.ready = ready
    app.state.verifact = state
    app.state.check_log = check_log
    app.state.feedback_store = feedback_store

    def log_check(request: Request, status: int, latency_ms: float) -> None:
        """Queue the check-log record of a /verify request that passed the rate limit (never raises)."""
        fields = getattr(request.state, "check", None)
        if check_log is None or fields is None:
            return
        try:
            service = state["service"]
            record = CheckRecord(created_at=datetime.now(timezone.utc), request_id=request.state.request_id,
                                 status=status, latency_ms=int(latency_ms), hmac_key_id=check_log.hmac_key_id,
                                 model_key=service.model_key if service is not None else None,
                                 verifier_sha256=state["info"].get("verifier_sha256"), git_sha=env.get("GIT_SHA"),
                                 **fields)
            check_log.writer.submit(record)
        except Exception as error:  # noqa: BLE001 - the check log must never break an answer
            event(log, "checklog_record_failed", logging.ERROR, error=type(error).__name__)

    @app.middleware("http")
    async def request_log(request: Request, call_next):
        request.state.request_id = uuid.uuid4().hex
        request.state.fields = {}
        request.state.started = time.perf_counter()
        response = await call_next(request)
        latency = round((time.perf_counter() - request.state.started) * 1000, 1)
        response.headers["X-Request-ID"] = request.state.request_id
        event(log, "request", request_id=request.state.request_id, method=request.method, path=request.url.path,
              status=response.status_code, latency_ms=latency, **request.state.fields)
        log_check(request, response.status_code, latency)
        return response

    if api_cfg.get("cors_origins"):
        app.add_middleware(CORSMiddleware, allow_origins=list(api_cfg["cors_origins"]), allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type", "X-API-Key"], expose_headers=["X-Request-ID"])
    app.add_middleware(BodySizeLimit, max_bytes=int(api_cfg["max_body_bytes"]))

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, error: RequestValidationError):
        # The default 422 body echoes the submitted text back; this one lists only what was wrong.
        problems = [{"loc": list(item.get("loc", [])), "msg": item.get("msg"), "type": item.get("type")}
                    for item in error.errors()]
        return JSONResponse({"detail": problems, "request_id": getattr(request.state, "request_id", None)},
                            status_code=422)

    errors = {code: {"model": ErrorBody} for code in (401, 413, 422, 429, 500, 503, 504)}

    @app.post("/verify", response_model=VerifyResponse, responses=errors, summary="Check a message")
    async def verify(body: VerifyRequest, request: Request,
                     x_api_key: str | None = Header(None, description="Trusted clients only"),
                     x_verifact_client: str | None = Header(None, description="The VeriFact web page sends `web`. "
                                                            "A statistics label only.")):
        try:
            client = identify(x_api_key, request.client.host if request.client else None, key_hashes)
        except InvalidApiKey:
            return _error(401, "invalid API key", request)
        request.state.fields["client"] = client.tier
        allowed, retry_after, rule = limiter.check(client)
        if not allowed:
            request.state.fields["limit"] = rule
            return _error(429, "rate limit exceeded", request, {"Retry-After": str(retry_after)})
        # From here on every answer is logged in the check log (429s are not: a flood can't grow the database).
        channel = channel_of(client, x_verifact_client)
        request.state.fields["channel"] = channel
        cleaned = clean_text(body.text)
        if check_log is not None:
            request.state.check = {"channel": channel, "message_hmac": check_log.hmac(cleaned)}
        if not cleaned:
            return _error(422, "the message has no text left after cleaning", request)
        if len(cleaned) > int(api_cfg["max_chars"]):
            return _error(422, f"the message is longer than {api_cfg['max_chars']} characters", request)
        service = state["service"]
        if service is None:
            return _error(503, f"service is {state['status']}", request, {"Retry-After": "10"})
        try:
            result, cached = await service.verify(body.text, body.include_retrieved)
        except Busy:
            return _error(503, "too many requests in progress", request, {"Retry-After": "2"})
        except asyncio.TimeoutError:
            return _error(504, "verification timed out", request)
        except Exception as error:  # noqa: BLE001 - never let the traceback (or its input) reach a log or client
            request.state.fields["error"] = type(error).__name__
            return _error(500, "internal error", request)
        request.state.fields.update(verdict=result["verdict"], language=result["language"],
                                    claims=len(result["claims"]), cache="hit" if cached else "miss",
                                    backend=f"{result['model']['verifier_backend']}/{result['model']['reranker_backend']}")
        if check_log is not None:
            request.state.check.update(language=result["language"], verdict=result["verdict"],
                                       n_claims=len(result["claims"]), cache_hit=cached, claims=claim_rows(result))
        check_id = None
        if pending is not None:
            # A new token for every answer (cache hits too): each one is handed to exactly one requester, so
            # "one vote per check" needs no voter identity.
            check_id = new_check_id()
            entry = pending_entry(request_id=request.state.request_id, channel=channel, result=result,
                                  model_key=service.model_key, message_hmac=request.state.check["message_hmac"],
                                  hmac_key_id=check_log.hmac_key_id)
            await asyncio.to_thread(pending.put, check_id, entry)
        latency = round((time.perf_counter() - request.state.started) * 1000, 1)
        return {**result, "request_id": request.state.request_id, "cached": cached, "latency_ms": latency,
                "check_id": check_id}

    feedback_errors = {code: {"model": ErrorBody} for code in (401, 404, 413, 422, 429, 503)}

    @app.post("/feedback", response_model=FeedbackResponse, responses=feedback_errors, summary="Rate a check")
    async def feedback(body: FeedbackRequest, request: Request,
                       x_api_key: str | None = Header(None, description="Trusted clients only")):
        """One rating per check (a later one replaces it). Stored with the check's claims, scrubbed of phone
        numbers, emails, links, @handles and ID numbers; the text is kept for 180 days."""
        try:
            client = identify(x_api_key, request.client.host if request.client else None, key_hashes)
        except InvalidApiKey:
            return _error(401, "invalid API key", request)
        request.state.fields["client"] = client.tier
        if feedback_store is None:
            return _error(503, "feedback is not available on this server", request)
        allowed, retry_after, rule = feedback_limiter.check(client)
        if not allowed:
            request.state.fields["limit"] = rule
            return _error(429, "rate limit exceeded", request, {"Retry-After": str(retry_after)})
        item = await asyncio.to_thread(pending.get, body.check_id)
        if item is None:
            return _error(404, "unknown check, or more than 24 hours old: check the message again to rate it", request)
        record, comment_removed = build_record(body.check_id, item, body.rating, body.reason, body.comment)
        removed = dict(record.claims_scrubbed)
        for kind, n in comment_removed.items():
            removed[kind] = removed.get(kind, 0) + n
        request.state.fields.update(rating=body.rating, reason=body.reason, channel=record.channel,
                                    scrubbed=removed or None)
        if not await asyncio.to_thread(feedback_store.save, record):
            return _error(503, "the rating can't be saved right now (nothing was stored); please try again later",
                          request, {"Retry-After": "60"})
        return {"request_id": request.state.request_id, "saved": True}

    @app.get("/health", response_model=Health, responses={503: {"model": Health}}, summary="Readiness")
    async def health():
        reachable = await asyncio.to_thread(cache.ping)
        body = {"status": state["status"], "cache": cache.kind, "cache_reachable": reachable, "error": state["error"],
                "database": check_log.writer.state if check_log is not None else "not_configured",
                "database_dropped": check_log.writer.dropped_total if check_log is not None else 0}
        # The status code depends on the models only: Docker's health check and deploys ignore the database.
        return JSONResponse(body, status_code=200 if state["status"] == "ok" else 503)

    @app.get("/version", response_model=Version, summary="Code and model versions")
    async def version():
        return {"app_version": __version__, "git_sha": env.get("GIT_SHA"), "model": state["info"],
                "started_at": started}

    return app


def __getattr__(name: str):
    # `uvicorn verifact.api.app:app` builds the app on first access, not at import time,
    # so importing this module (tests, export_openapi.py) doesn't read the config.
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
