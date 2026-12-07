# Serving the VeriFact API (Phase 3, M1)

## Endpoints
| Method | Path | What it does |
|---|---|---|
| POST | `/verify` | `{"text": "...", "include_retrieved": false}` → the verdict, the per-claim results with evidence (source, URL, licence, scores), the model versions, `cached`, `latency_ms` and `check_id` (null when feedback is off) |
| POST | `/feedback` | `{"check_id": "...", "rating": "up" \| "down", "reason": "...", "comment": "..."}` → `{"saved": true}`. One vote per check (a later one replaces it), for 24 hours. 404 unknown or too old · 503 can't be stored right now (nothing was). Only with the database (M4, PR B); limits: 10/minute and 100/day per IP |
| GET | `/health` | 200 `{"status": "ok", ...}` once the models are loaded; 503 while loading or after a failure |
| GET | `/version` | App version, git commit, verifier fingerprint, backends, corpus and config hashes |
| GET | `/docs`, `/openapi.json` | Interactive docs and the spec. A copy is kept in [`openapi.json`](openapi.json) (`python scripts/export_openapi.py`) |

Errors: 401 bad API key · 413 body > 16 KB · 422 invalid or > 2,000 characters after
cleaning · 429 rate limit (with `Retry-After`) · 503 loading or overloaded · 504 timeout.

## Run it locally
```bash
pip install -r requirements.txt -r requirements-serving.txt
python scripts/export_onnx.py          # -> artifacts/onnx/{verifier,reranker}/ (+ export_manifest.json)
python scripts/check_onnx_parity.py    # -> results/serving/onnx_parity.json (pre-registered gates)
# optional, for the shared cache and rate-limit counters (otherwise in-process):
docker run -d -p 6379:6379 redis:7-alpine && set REDIS_URL=redis://localhost:6379/0
set PYTHONPATH=src
uvicorn verifact.api.app:app --port 8000 --no-access-log     # http://localhost:8000/docs
curl -X POST localhost:8000/verify -H "content-type: application/json" -d "{\"text\": \"Ranchi is the capital of Bihar.\"}"
```
## Run it in Docker (M2)
```bash
cp .env.example .env                  # then set HF_TOKEN to a READ-ONLY token for the model bundle
GIT_SHA=$(git rev-parse HEAD) docker compose up --build -d      # api + redis
curl localhost:8000/health            # 503 "loading" until the models are in, then 200
docker compose --profile db up -d     # also postgres: the check log (M4, see below)
python scripts/check_image.py verifact-api:local                 # size + no-secrets check
python scripts/measure_container_start.py --out results/serving/docker_start.json
```
- **What is in the image.**
  - Python 3.12, the API's own dependencies (`requirements-api.txt`, exact pins, CPU-only torch), the installed package, and `configs/serving.yaml` + `configs/pipeline.yaml`.
  - `.dockerignore` is an allow-list, so `.env`, `.git`, `data/` and `artifacts/` never reach the build.
  - No model weights and no secrets. `scripts/check_image.py` scans every file, the image config and the layer history; CI runs it on every pull request.
- **Where the models come from.**
  - The image pins the bundle: `BUNDLE_REPO` / `BUNDLE_REVISION` build args → `VERIFACT_IMAGE_SET`. `VERIFACT_SET` is applied after it, so a deployment can still override a setting.
  - On start, only the files this config serves are downloaded (`loader.bundle_patterns`). With the verifier on ONNX fp32 and the re-ranker on PyTorch, that skips both int8 files and the ONNX re-ranker (about 1.1 GB). The PyTorch verifier still comes: on `backend: auto` it is the fallback.
  - Everything is cached in the `hf-cache` volume, so a restart does not download again.
- **Secrets.** Compose passes `HF_TOKEN` as a secret *file* under `/run/secrets/`, and Postgres' passwords come from files in `./secrets` (see *Database*). They are not environment variables, so `docker inspect` can't show them; `huggingface_hub` reads the file through `HF_TOKEN_PATH`.
  - Compose prefers a variable set in your shell over `.env`. If your shell has a (write) `HF_TOKEN` from `huggingface-cli login` work, run `env -u HF_TOKEN docker compose up` so the read-only token in `.env` is the one used.
- **Runtime.** A non-root user (uid 10001), one uvicorn process (more workers would load every model again), and a health check on `/health` with a 20-minute start period for the first download. A server that can't load its models exits, and `restart: unless-stopped` starts it again.
- **CI** (`.github/workflows/`): `ci.yml` runs ruff, the offline tests, and the image build on native amd64 and arm64 runners, with a smoke test and the no-secrets check. `image.yml` pushes `ghcr.io/<owner>/verifact-api:sha-<commit>` (amd64 + arm64) on main. Actions are pinned to commit SHAs; Dependabot proposes updates.

### Database: the check log (M4, optional)
The same Postgres as the server (image, user, settings, `pg_hba.conf`), behind the `db` profile. Without
its secret files the API runs as before with `"database":"not_configured"` in `/health`. What it stores
(no message text, no IP address): [`plans/m4.md`](plans/m4.md).
```bash
python - <<'PY'                       # three local secret files in ./secrets (gitignored); nothing printed
import os, secrets
os.makedirs("secrets/api", exist_ok=True)
for name in ("postgres_password", "api/db_password", "api/checklog_hmac_key"):
    path = os.path.join("secrets", name)
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_urlsafe(32))
PY
docker compose --profile db up -d postgres
# Once, after the first start: the migrations, then the API role's password (read inside the container).
for f in deploy/migrations/0*.sql; do
  docker compose exec -T postgres psql -X -q -1 -v ON_ERROR_STOP=1 -U verifact -d verifact -f - < "$f"
done
printf '%s\n' '\set pw `cat /run/secrets/db_password`' "ALTER ROLE verifact_app WITH LOGIN PASSWORD :'pw';" |
  docker compose exec -T postgres psql -X -q -v ON_ERROR_STOP=1 -U verifact -d verifact -f -
docker compose --profile db up -d     # the API too; /health then says "database":"ok"
docker compose exec postgres psql -U verifact -d verifact -c "SELECT channel, status, verdict FROM checks"
```
On the server `deploy.sh` does the migrations and the password on every deploy, keeping a ledger of
applied files (`docs/operations.md`, "Database"); this loop has none, so run it once per new migration
file. The laptop's database holds only your own test checks: anything from the server (backups, later
feedback exports) belongs in the private folder outside the repo (`VERIFACT_PRIVATE_DIR`), never here.

Load test (starts the server itself for each backend and cache mode):
```bash
pip install -r requirements-loadtest.txt
python scripts/run_loadtest.py --label laptop     # -> results/serving/loadtest_laptop.json
```

## Design notes (why it is built this way)
- **Two backends, one interface.**
  - `OnnxVerifier` and `OnnxCrossEncoder` have the same methods as the PyTorch classes.
  - `serving.backend: auto` uses ONNX when its files load, and falls back to PyTorch otherwise.
  - Both backends share one tokenisation function (`models.classifier.encode`), so any difference between them comes from the model maths alone.
- **Exports are tied to the model.**
  - Each export records the source model's fingerprint, which is the one `trained.json` holds.
  - The server refuses an export made from a different model than `verifier.sha256` names.
  - It also refuses a re-ranker export whose model or revision differs from the config.
- **Quantisation profile.** Dynamic int8 quantisation of every mDeBERTa MatMul changed 69% of labels. The causes are activation outliers in the feed-forward layers and int8 saturation on AVX2 CPUs. ONNX Runtime's documented fix for saturation, `reduce_range=True` (7-bit weights), still left only 55% of labels unchanged across all layers, so saturation is not the whole story. The verifier's int8 file therefore quantises only the embeddings and the attention-output layers.
- **Choosing int8 or fp32.** `scripts/check_onnx_parity.py` applies fixed, pre-registered gates first, then measured latency:
  - int8 is served only if every int8 gate passes **and** it is at least 15% faster than fp32 ONNX at the production batch shape;
  - otherwise fp32 ONNX is served. It gives the trained model's exact probabilities, and memory is not a constraint on a 16 GB host.
  - the chosen ONNX file must also be faster than PyTorch, or that model stays on PyTorch (`variant: pytorch`).
  - On the laptop this chose **ONNX fp32 for the verifier** (16% faster than PyTorch; int8 only 3% faster than fp32) and **PyTorch for the cross-encoder**. There, int8 failed the floor-flip gate, and ONNX fp32 was about 60% slower than PyTorch at 50 pairs per claim. Sorting batches by length and ONNX Runtime's transformer optimiser did not close the gap: the optimiser found no attention pattern to fuse in the TorchScript graph. The cause is not known. The pairs are short (median 187 tokens, only 0.2% over 256), so it is not long sequences.
  - Dynamic int8 sets its activation scale per batch, so an int8 score depends on the other pairs in its batch. Reordering batches moved the cross-encoder's floor flips from 0.45% to 0.58%. fp32 is unaffected.
  - The report's macro-F1 averages only over labels present in each set. test_time has no NOT ENOUGH INFO rows.
  - The models are loaded one at a time to keep peak memory low.
- **CPU budget.**
  - At most `max_concurrent_inference` requests run at once.
  - Each has `threads` = vCPUs / max_concurrent_inference: its own ONNX session from a pool, and `torch.set_num_threads` for the dense encoder.
  - Running requests therefore never oversubscribe the cores.
  - Up to `max_queue` requests may wait; more get 503 straight away, with `Retry-After`.
- **Timeouts free their slot.** A request that passes `request_timeout_s` gets 504.
  - Its thread can't be killed, so the pipeline calls a checkpoint between stages: before each claim's retrieval, before re-ranking, and before verification.
  - Past the deadline the checkpoint raises `DeadlineExceeded`, and the remaining work is dropped.
  - A request that waited in the queue past its deadline never starts.
  - Without this, the first load test's timed-out requests kept holding slots, and the queue filled with instant 503s.
- **Re-rank depth (M1.5).** `retrieval.rerank_depth`, `rerank_dense_extra` and `reranker_max_length` (all null = re-rank all 50 at 512 tokens) trade latency for evidence.
  - Depth 20 is 2.4x faster for a single user, but it loses relevant cross-lingual passages, so the default stays at 50.
  - Measure before changing them: `scripts/measure_rerank_depth.py`.
- **Latency (laptop, 12 vCPUs).** Uncached: about 7.5 s p50 / 9.2 s p95 at 2 concurrent requests. Cached: at most 16 ms p95. See `RESULTS.md`.
  - The re-ranker (50 candidates of about 190 tokens per claim) dominates.
  - These numbers are to be re-measured on the M3 host; on 2–4 vCPUs expect much worse.
- **Cache.**
  - The key is `sha256(clean_text(message), model key)`. The pipeline's first step is `clean_text`, so equal keys always mean equal verdicts.
  - The model key (verifier fingerprint, backends, config hash) means a model or threshold change never serves an old verdict.
  - The TTL is 24 h.
  - A Redis failure counts as a miss, never as an error.
- **Rate limits.**
  - Anonymous clients: 10/min and 200/day per IP.
  - Trusted clients send `X-API-Key` and get their own higher limit.
  - The server holds only SHA-256 hashes of the keys (`VERIFACT_API_KEY_HASHES`).
  - If the limit store is down, requests are allowed through.
- **Privacy.**
  - Logs are JSON lines with whitelisted fields only: request id, path, status, latency, verdict, language, number of claims, cache hit/miss, backend, client tier.
  - The message text and extracted claims are never logged.
  - Exceptions are logged by type only.
  - The 422 body does not echo the input.
  - PII scrubbing for stored data comes in M4.
- **Deployment rules enforced at startup.**
  - The relevance floor must be on.
  - The corpus may only hold `allowed_sources` (Wikipedia and demo text), so collected fact-check article text can't be served.
  - A model bundle must be pinned to a full commit hash.
- **Models on a server (M2/M3).** Deployment itself (Azure VM, Caddy, deploy on merge) is in [`deploy.md`](deploy.md).
  - `serving.bundle` names a private Hugging Face model repo and revision. It is downloaded with `HF_TOKEN` into `HF_HOME`, which should be a persistent volume.
  - No weights go in the image.
  - In a container, set `serving.threads` explicitly: Python sees the host's CPU count, not the container's quota.
