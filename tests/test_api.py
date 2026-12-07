"""The FastAPI service with a fake pipeline (offline, no models): validation, cache,
rate limits, API keys, CORS, health/version, overload, and log privacy."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from verifact.api.app import create_app  # noqa: E402
from verifact.api.cache import MemoryCache, cache_key, model_key  # noqa: E402
from verifact.api.limits import hash_key, parse_key_hashes  # noqa: E402
from verifact.api.service import Busy, VerifyService  # noqa: E402
from verifact.labels import REFUTES  # noqa: E402
from verifact.pipeline.aggregate import ClaimVerdict, EvidenceJudgement, aggregate_message  # noqa: E402
from verifact.pipeline.pipeline import DeadlineExceeded  # noqa: E402
from verifact.serving.loader import Loaded, ServingConfigError, check_corpus_sources, inference_threads  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SECRET_TEXT = "Zorblax Quintavius moved the capital of Bihar to Ranchi in 1612."
INFO = {"verifier_sha256": "d04da90d", "verifier_backend": "onnx-fp32", "reranker": "ce@rev",
        "reranker_backend": "onnx-int8", "dense_model": "e5@rev", "config_sha256": "abc",
        "threads_per_request": 1, "max_concurrent_inference": 2, "corpus_passages": 2}
PASSAGE = {"id": "p1", "title": "Ranchi", "text": "Ranchi is the capital of Jharkhand.", "url": "https://en.wikipedia.org/wiki/Ranchi",
           "lang": "en", "source": "wikipedia", "score": 0.1, "rerank_score": 3.2}


class FakePipeline:
    def __init__(self, error: Exception | None = None, delay: float = 0.0):
        self.calls, self.error, self.delay = 0, error, delay

    def verify(self, message: str, checkpoint=None):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        if self.error:
            raise self.error
        probs = {"SUPPORTS": 0.01, "REFUTES": 0.97, "NOT ENOUGH INFO": 0.02}
        claim = ClaimVerdict(message.strip(), REFUTES, 0.97, [EvidenceJudgement(PASSAGE, probs)], PASSAGE)
        return aggregate_message([claim], "en")


@pytest.fixture
def config(tmp_path):
    def write(**changes) -> str:
        pipeline = yaml.safe_load((ROOT / "configs" / "pipeline.yaml").read_text(encoding="utf-8"))
        pipeline["retrieval"].update(changes.pop("retrieval", {}))
        (tmp_path / "pipeline.yaml").write_text(yaml.safe_dump(pipeline, allow_unicode=True), encoding="utf-8")
        cfg = yaml.safe_load((ROOT / "configs" / "serving.yaml").read_text(encoding="utf-8"))
        cfg["serving"]["pipeline_config"] = str(tmp_path / "pipeline.yaml")
        cfg["serving"]["exit_on_load_failure"] = False
        for section, values in changes.items():
            for key, value in values.items():
                cfg[section][key] = value
        path = tmp_path / "serving.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        return str(path)
    return write


def make_client(path: str, pipeline=None, env=None, loader=None):
    pipeline = pipeline or FakePipeline()
    app = create_app(path, loader=loader or (lambda cfg: Loaded(pipeline, dict(INFO))), env=env or {})
    return app, pipeline


def start(app) -> TestClient:
    client = TestClient(app)
    client.__enter__()
    assert app.state.ready.wait(5)
    return client


def test_verify_returns_the_schema_and_caches_the_second_call(config):
    app, pipeline = make_client(config())
    client = start(app)
    first = client.post("/verify", json={"text": SECRET_TEXT})
    assert first.status_code == 200, first.text
    body = first.json()
    assert body["verdict"] == "FALSE" and body["cached"] is False and first.headers["X-Request-ID"] == body["request_id"]
    evidence = body["claims"][0]["evidence"][0]
    assert evidence["licence"] == "CC BY-SA 4.0" and evidence["probabilities"]["REFUTES"] == 0.97
    assert body["model"]["verifier_backend"] == "onnx-fp32"
    second = client.post("/verify", json={"text": "  " + SECRET_TEXT + "  "})  # same cleaned text
    assert second.json()["cached"] is True and pipeline.calls == 1
    client.__exit__(None, None, None)


def test_cache_key_depends_on_cleaned_text_model_and_options():
    model = model_key(INFO)
    assert cache_key("Hello  world 🙂", model, False) == cache_key("Hello world", model, False)
    assert cache_key("Hello world", model, False) != cache_key("hello world", model, False)  # case matters
    assert cache_key("Hello world", model, False) != cache_key("Hello world", model, True)
    assert model != model_key({**INFO, "verifier_sha256": "other"})
    clock = [0.0]
    cache = MemoryCache(max_entries=2, ttl_s=10, clock=lambda: clock[0])
    cache.set("a", {"x": 1})
    cache.set("b", {"x": 2})
    cache.set("c", {"x": 3})
    assert cache.get("a") is None and cache.get("c") == {"x": 3}   # least recently used is evicted
    clock[0] = 11
    assert cache.get("c") is None                                  # expired


def test_input_limits_and_validation_never_echo_the_text(config):
    app, _ = make_client(config())
    client = start(app)
    assert client.post("/verify", json={"text": ""}).status_code == 422
    assert client.post("/verify", json={"text": "🙂🙂 https://example.com"}).status_code == 422  # nothing after cleaning
    too_long = client.post("/verify", json={"text": "a" * 2001})
    assert too_long.status_code == 422 and "2000" in too_long.json()["detail"]
    extra = client.post("/verify", json={"text": SECRET_TEXT, "admin": True})
    assert extra.status_code == 422 and SECRET_TEXT not in extra.text
    huge = client.post("/verify", content=json.dumps({"text": "a" * 20000}), headers={"content-type": "application/json"})
    assert huge.status_code == 413
    client.__exit__(None, None, None)


def test_rate_limits_per_ip_and_per_api_key(config):
    key = "test-bot-key-123"
    path = config(api={"rate_limits": {"enabled": True, "anonymous": ["2/minute"], "api_key": ["4/minute"]}})
    app, _ = make_client(path, env={"VERIFACT_API_KEY_HASHES": hash_key(key)})
    client = start(app)
    assert [client.post("/verify", json={"text": SECRET_TEXT}).status_code for _ in range(2)] == [200, 200]
    limited = client.post("/verify", json={"text": SECRET_TEXT})
    assert limited.status_code == 429 and int(limited.headers["Retry-After"]) >= 1
    statuses = [client.post("/verify", json={"text": SECRET_TEXT}, headers={"X-API-Key": key}).status_code
                for _ in range(5)]
    assert statuses == [200, 200, 200, 200, 429]          # the key has its own, higher limit
    assert client.post("/verify", json={"text": SECRET_TEXT}, headers={"X-API-Key": "wrong"}).status_code == 401
    client.__exit__(None, None, None)
    with pytest.raises(ValueError):
        parse_key_hashes(key)                              # raw keys are refused; only hashes are accepted


def test_health_is_503_while_loading_then_ok_and_version_reports_models(config):
    release = threading.Event()

    def slow_loader(cfg):
        release.wait(5)
        return Loaded(FakePipeline(), dict(INFO))

    app, _ = make_client(config(), loader=slow_loader, env={"GIT_SHA": "abc123"})
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "loading"
        assert client.get("/health").status_code == 503
        assert client.post("/verify", json={"text": SECRET_TEXT}).status_code == 503
        release.set()
        assert app.state.ready.wait(5)
        health = client.get("/health")
        assert health.status_code == 200 and health.json() == {"status": "ok", "cache": "memory",
                                                                "cache_reachable": True, "error": None,
                                                                "database": "not_configured", "database_dropped": 0}
        version = client.get("/version").json()
        assert version["git_sha"] == "abc123" and version["model"]["verifier_sha256"] == "d04da90d"


def test_load_failure_is_reported_by_type_only(config):
    def broken(cfg):
        raise RuntimeError(SECRET_TEXT)

    app, _ = make_client(config(), loader=broken)
    client = start(app)
    health = client.get("/health")
    assert health.status_code == 503 and health.json()["error"] == "RuntimeError" and SECRET_TEXT not in health.text
    client.__exit__(None, None, None)


def test_server_refuses_to_start_without_the_relevance_floor_or_with_a_bad_corpus(config):
    with pytest.raises(ServingConfigError):
        create_app(config(retrieval={"min_rerank_score": None}), loader=lambda cfg: None, env={})
    with pytest.raises(ServingConfigError):
        check_corpus_sources([{"source": "wikipedia"}, {"source": "google-factcheck"}], ["wikipedia", "demo"])
    check_corpus_sources([{"source": "wikipedia"}, {"source": "demo"}], ["wikipedia", "demo"])


def test_cors_is_off_by_default_and_follows_the_config(config):
    app, _ = make_client(config())
    client = start(app)
    preflight = {"Origin": "https://web.example", "Access-Control-Request-Method": "POST"}
    assert "access-control-allow-origin" not in client.options("/verify", headers=preflight).headers
    client.__exit__(None, None, None)
    app, _ = make_client(config(api={"cors_origins": ["https://web.example"]}))
    client = start(app)
    assert client.options("/verify", headers=preflight).headers["access-control-allow-origin"] == "https://web.example"
    client.__exit__(None, None, None)


def test_logs_never_contain_the_message_or_its_claims(config, capsys):
    app, _ = make_client(config())
    client = start(app)
    assert client.post("/verify", json={"text": SECRET_TEXT}).status_code == 200
    assert client.post("/verify", json={"text": SECRET_TEXT}).json()["cached"] is True
    client.post("/verify", json={"text": SECRET_TEXT, "bad": 1})
    client.__exit__(None, None, None)
    broken, _ = make_client(config(), pipeline=FakePipeline(error=ValueError(SECRET_TEXT)))
    client = start(broken)
    failed = client.post("/verify", json={"text": SECRET_TEXT})
    assert failed.status_code == 500 and SECRET_TEXT not in failed.text
    client.__exit__(None, None, None)
    out = capsys.readouterr()
    lines = [json.loads(line) for line in out.out.splitlines() if line.startswith("{")]
    requests = [line for line in lines if line["event"] == "request" and line["path"] == "/verify"]
    assert {line.get("cache") for line in requests} >= {"hit", "miss"} and any(r.get("error") == "ValueError"
                                                                              for r in requests)
    assert all({"request_id", "latency_ms", "status"} <= set(line) for line in requests)
    for word in ("Zorblax", "Quintavius", "1612"):
        assert word not in out.out and word not in out.err


def test_overload_gives_busy_and_slow_requests_time_out():
    async def scenario():
        serving = {"max_concurrent_inference": 1, "max_queue": 0, "request_timeout_s": 0.2, "source_licences": {}}
        service = VerifyService(FakePipeline(delay=0.5), dict(INFO), MemoryCache(), serving)
        first = asyncio.create_task(service.verify("one message here for the test"))
        await asyncio.sleep(0.05)
        with pytest.raises(Busy):
            await service.verify("another message for the test")
        with pytest.raises(asyncio.TimeoutError):
            await first
        assert service.in_flight == 1          # the timed-out work is still running and still counted
        await asyncio.sleep(0.6)
        assert service.in_flight == 0
        service.shutdown()

    asyncio.run(scenario())


class StagedPipeline(FakePipeline):
    """A slow fake pipeline: three stages of ``stage_s`` each, with a checkpoint before each."""

    def __init__(self, stage_s: float):
        super().__init__()
        self.stage_s, self.finished = stage_s, []

    def verify(self, message: str, checkpoint=None):
        self.calls += 1
        for stage in ("retrieval", "rerank", "verification"):
            checkpoint(stage)
            time.sleep(self.stage_s)
            self.finished.append(stage)
        return super().verify(message)


def test_timed_out_requests_stop_at_the_next_stage_and_free_their_slot():
    async def scenario():
        serving = {"max_concurrent_inference": 1, "max_queue": 1, "request_timeout_s": 0.25, "source_licences": {}}
        pipeline = StagedPipeline(stage_s=0.15)
        service = VerifyService(pipeline, dict(INFO), MemoryCache(), serving)
        first = asyncio.create_task(service.verify("first slow message for the test"))
        await asyncio.sleep(0.02)
        second = asyncio.create_task(service.verify("second message waits in the queue"))
        for task in (first, second):
            with pytest.raises(asyncio.TimeoutError):
                await task
        await asyncio.sleep(0.25)
        # The first request passed the retrieval and rerank checkpoints (0.0 s, 0.15 s) and was
        # dropped at the verification one (0.30 s > 0.25 s): its last stage never ran. The second
        # waited in the queue past its own deadline and never started.
        assert pipeline.finished == ["retrieval", "rerank"] and pipeline.calls == 1
        assert service.abandoned == 2 and service.in_flight == 0
        service.shutdown()

    asyncio.run(scenario())


def test_overload_503_tells_clients_when_to_retry(config):
    app, _ = make_client(config())
    client = start(app)

    async def busy(*args, **kwargs):
        raise Busy()

    app.state.verifact["service"].verify = busy
    response = client.post("/verify", json={"text": "Ranchi is the capital of Jharkhand."})
    assert response.status_code == 503 and int(response.headers["Retry-After"]) >= 1
    client.__exit__(None, None, None)


def test_threads_default_to_cpus_per_concurrent_request(monkeypatch):
    import verifact.serving.loader as loader

    monkeypatch.setattr(loader, "cpu_count", lambda: 12)
    assert inference_threads({"max_concurrent_inference": 2, "threads": None}) == 6
    assert inference_threads({"max_concurrent_inference": 4, "threads": None}) == 3
    assert inference_threads({"max_concurrent_inference": 2, "threads": 3}) == 3
    monkeypatch.setattr(loader, "cpu_count", lambda: 1)
    assert inference_threads({"max_concurrent_inference": 2, "threads": None}) == 1


def test_openapi_spec_lists_the_four_endpoints_and_their_errors(config):
    app, _ = make_client(config())
    spec = app.openapi()
    assert set(spec["paths"]) == {"/verify", "/feedback", "/health", "/version"}
    responses = spec["paths"]["/verify"]["post"]["responses"]
    assert {"200", "401", "413", "422", "429", "503", "504"} <= set(responses)
    assert {"200", "401", "404", "422", "429", "503"} <= set(spec["paths"]["/feedback"]["post"]["responses"])
    for name in ("VerifyRequest", "FeedbackRequest"):          # a client can't add fields such as claim text
        assert spec["components"]["schemas"][name]["additionalProperties"] is False


def test_a_model_bundle_must_be_pinned_to_a_commit(config):
    from verifact.serving.loader import check_serving_config, load_serving_config

    cfg = load_serving_config(config())
    cfg["serving"]["bundle"] = {"repo_id": "someone/verifact-models", "revision": "main"}
    with pytest.raises(ServingConfigError, match="commit hash"):
        check_serving_config(cfg)
    cfg["serving"]["bundle"]["revision"] = "0123456789abcdef0123456789abcdef01234567"
    check_serving_config(cfg)


def test_a_checkpoint_firing_before_wait_for_is_still_a_timeout():
    class Expired(FakePipeline):
        def verify(self, message, checkpoint=None):
            self.calls += 1
            raise DeadlineExceeded("rerank")

    async def scenario():
        serving = {"max_concurrent_inference": 1, "max_queue": 0, "request_timeout_s": 5, "source_licences": {}}
        service = VerifyService(Expired(), dict(INFO), MemoryCache(), serving)
        with pytest.raises(asyncio.TimeoutError):
            await service.verify("a message whose deadline already passed")
        service.shutdown()

    asyncio.run(scenario())


def test_image_settings_apply_first_and_deployment_settings_override_them(config):
    from verifact.api.app import env_overrides

    pin = "0123456789abcdef0123456789abcdef01234567"
    env = {"VERIFACT_IMAGE_SET": f"serving.bundle.repo_id=someone/m;serving.bundle.revision={pin}",
           "VERIFACT_SET": "serving.threads=2;serving.bundle.repo_id=other/m"}
    assert env_overrides(env) == ["serving.bundle.repo_id=someone/m", f"serving.bundle.revision={pin}",
                                  "serving.threads=2", "serving.bundle.repo_id=other/m"]
    app, _ = make_client(config(), env=env)    # passes the startup check: the pin is a full commit hash
    assert app.state.verifact["status"] == "loading"
    bad = {"VERIFACT_IMAGE_SET": "serving.bundle.repo_id=someone/m;serving.bundle.revision=main"}
    with pytest.raises(ServingConfigError, match="commit hash"):
        make_client(config(), env=bad)


# ---- the check log (M4) ------------------------------------------------------------------------------

def checklog_app(config, tmp_path, db, env=None, **changes):
    from tests.test_store import write_secrets
    write_secrets(tmp_path / "secrets", key="test-hmac-key")
    path = config(store={"secrets_dir": str(tmp_path / "secrets"), "backoff_s": 30}, **changes)
    pipeline = FakePipeline()
    app = create_app(path, loader=lambda cfg: Loaded(pipeline, dict(INFO)), env=env or {"GIT_SHA": "abc123"},
                     store_connect=db.connect)
    return app


def written_checks(db) -> list[dict]:
    from verifact.store.checklog import CHECK_COLUMNS, INSERT_CHECK
    return [dict(zip(CHECK_COLUMNS, params)) for statements in db.committed
            for sql, params in statements if sql == INSERT_CHECK]


def test_every_answer_after_the_rate_limit_is_logged_without_text(config, tmp_path):
    from tests.test_store import FakeDB, wait_for
    from verifact.store.checklog import INSERT_CLAIM, message_hmac
    db, key = FakeDB(), "bot-key-for-the-test"
    path_changes = {"api": {"rate_limits": {"enabled": True, "anonymous": ["3/minute"], "api_key": ["9/minute"]}}}
    app = checklog_app(config, tmp_path, db, env={"GIT_SHA": "abc123", "VERIFACT_API_KEY_HASHES": f"bot={hash_key(key)}"},
                       **path_changes)
    client = start(app)
    first = client.post("/verify", json={"text": SECRET_TEXT}, headers={"X-VeriFact-Client": "web"})
    client.post("/verify", json={"text": SECRET_TEXT}, headers={"X-VeriFact-Client": "web"})         # cache hit
    client.post("/verify", json={"text": "🙂🙂"})                                                       # 422
    assert client.post("/verify", json={"text": SECRET_TEXT}).status_code == 429                       # not logged
    client.post("/verify", json={"text": SECRET_TEXT}, headers={"X-API-Key": key})                     # the bot
    assert wait_for(lambda: len(written_checks(db)) == 4)
    rows = written_checks(db)
    assert [(r["channel"], r["status"], r["cache_hit"]) for r in rows] == [
        ("web", 200, False), ("web", 200, True), ("api", 422, None), ("bot", 200, True)]
    assert rows[0]["request_id"].hex == first.json()["request_id"]
    assert rows[0]["message_hmac"] == message_hmac(b"test-hmac-key", SECRET_TEXT)
    assert (rows[0]["verdict"], rows[0]["language"], rows[0]["n_claims"], rows[0]["git_sha"]) == ("FALSE", "en", 1, "abc123")
    assert rows[0]["verifier_sha256"] == INFO["verifier_sha256"] and rows[0]["hmac_key_id"] == 1
    claims = [params for statements in db.committed for sql, params in statements if sql == INSERT_CLAIM]
    assert claims[0][2:] == ("REFUTES", 0.97, "p1", ["p1"])
    everything = repr(db.committed)
    assert SECRET_TEXT not in everything and "Zorblax" not in everything and "testclient" not in everything
    health = client.get("/health").json()
    assert health["database"] == "ok" and health["database_dropped"] == 0
    client.__exit__(None, None, None)


def test_a_down_or_slow_database_never_delays_verify_or_fails_health(config, tmp_path):
    from tests.test_store import FakeDB, wait_for
    db = FakeDB(fail=True)
    app = checklog_app(config, tmp_path, db)
    client = start(app)
    assert wait_for(lambda: app.state.check_log.writer.state == "down")
    began = time.perf_counter()
    response = client.post("/verify", json={"text": SECRET_TEXT})
    assert response.status_code == 200 and time.perf_counter() - began < 1.0
    assert wait_for(lambda: app.state.check_log.writer.dropped_total == 1)
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["database"] == "down"
    assert health.json()["database_dropped"] == 1
    client.__exit__(None, None, None)

    slow = FakeDB(delay=2.0)                       # every statement takes 2 s (the role's statement_timeout)
    app = checklog_app(config, tmp_path, slow)
    client = start(app)
    began = time.perf_counter()
    assert [client.post("/verify", json={"text": f"{SECRET_TEXT} {i}"}).status_code for i in range(3)] == [200] * 3
    assert time.perf_counter() - began < 1.5
    client.__exit__(None, None, None)
