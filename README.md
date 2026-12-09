# VeriFact: Evidence-Based Multilingual Fake News Detection

[![CI](https://github.com/the-rogue-developer/verifact/actions/workflows/ci.yml/badge.svg)](https://github.com/the-rogue-developer/verifact/actions/workflows/ci.yml)

VeriFact checks short messages (WhatsApp-style forwards, headlines) in **English, Hindi (Devanagari) and
Hinglish (Hindi in Roman script)** the way a human fact-checker does. It finds the factual claims,
retrieves evidence from a knowledge base, and uses a fine-tuned multilingual NLI model to decide whether
the evidence **supports** or **refutes** each claim. It then shows that evidence, with its source and
licence, as proof.

It does **not** label a message fake or real from its writing style. A style classifier can't tell you
*why*, and it can be fooled by a true claim written sensationally. VeriFact's verdict always points at the
passage it came from.

**Try it live: <https://verifact-ritikesh.duckdns.org/>**: a web page, a JSON API (`/docs`) and a Telegram
bot, all on one Azure VM.

> B.Tech minor project, BIT Mesra (2026). Maintainer: Ritikesh Kunwar.
> Development plan and status: [ROADMAP.md](ROADMAP.md). Every number below comes from [RESULTS.md](RESULTS.md).

---

## Contents
- [How it works](#how-it-works)
- [Results](#results)
- [Known limitations](#known-limitations)
- [Using it](#using-it)
- [Quick start (local)](#quick-start-local)
- [Training and reproducing the results](#training-and-reproducing-the-results)
- [Deployment](#deployment)
- [Repository layout](#repository-layout)
- [Project status](#project-status)
- [Documentation map](#documentation-map)
- [Privacy](#privacy)
- [Acknowledgements](#acknowledgements)

---

## How it works

```
message ─► clean ─► language ID (en / hi / hi-Latn) ─► claim extraction (≤ 5 claims)
                                        │  per claim
                                        ▼
     BM25  +  dense (multilingual-e5, FAISS) ─► RRF fusion (top 50 each) ─► cross-encoder re-rank
                                        │  relevance floor: drop passages scoring < −0.37
                                        ▼  top 3 passages
     NLI verifier (mDeBERTa-v3):  [CLS] claim [SEP] evidence [SEP] ─► SUPPORTS / REFUTES / NOT ENOUGH INFO
                                        │
                                        ▼
     rank-weighted aggregation ─► TRUE / FALSE / PARTLY VERIFIED / UNVERIFIED  (+ evidence, source, licence)
```

| Stage | What it does | Why it's built this way |
|---|---|---|
| Cleaning (`preprocess/clean.py`) | NFC-normalise; strip URLs, @mentions, emojis and "forwarded as received" boilerplate in all three languages | Keeps Hindi vowel signs (matras) and the danda (।): dropping them changes words |
| Language ID (`preprocess/langid.py`) | Devanagari ratio ≥ 1/3 → `hi`; romanised Hindi function words → `hi-Latn`; else `en` | Off-the-shelf detectors call Hinglish "English" |
| Claim extraction (`preprocess/claims.py`) | Heuristic check-worthy sentence filter, at most 5 claims | A trained detector can be plugged in via `claim_detector.model_dir` |
| Sparse retrieval (`retrieval/bm25.py`) | BM25 (k1 = 1.5, b = 0.75) | Tokenises on whitespace and punctuation, **not** regex `\w`, which splits Hindi words at vowel signs |
| Dense retrieval (`retrieval/dense.py`) | `intfloat/multilingual-e5-base` + FAISS inner product | Finds cross-lingual evidence (Hindi claim, English passage) that BM25 can't |
| Fusion + re-rank (`retrieval/hybrid.py`) | Reciprocal rank fusion (k = 60), then `mmarco-mMiniLMv2` cross-encoder | RRF needs no score calibration between retrievers; the cross-encoder reads claim and passage together |
| Relevance floor | Passages under a tuned cross-encoder score are dropped; no passage left → UNVERIFIED without calling the verifier | Stops "evidence" that's merely on the same page from producing a verdict (Task 1.5) |
| Verifier (`models/classifier.py`) | mDeBERTa-v3-base fine-tuned for 3-way NLI (Stage 3b, seed 2026) | One multilingual model for all three languages; trained on FEVER, translated Hindi FEVER and real fact-checks |
| Aggregation (`pipeline/aggregate.py`) | Rank weights 0.7^(r−1); REFUTES checked first (≥ 0.6), then SUPPORTS (≥ 0.6), else NEI. Message: any REFUTES → FALSE; all SUPPORTS → TRUE; SUPPORTS + NEI → PARTLY VERIFIED; else UNVERIFIED | A single refuted claim makes a forward false; one strong passage outweighs several weak ones |
| Style fallback (optional) | If every claim is NEI and a style classifier is configured, a caution note is added | It never changes the verdict: style is a hint, not evidence |

**Knowledge base:** 1,781 passages from 493 documents (390 English and 70 Hindi Wikipedia lead sections,
plus 33 demo documents), 120-word chunks with 30-word overlap. The deployed server refuses to start with
any source other than Wikipedia and demo text (`allowed_sources`), so collected fact-check article text is
never served.

---

## Results

Full tables, seeds, commits, dataset revisions and caveats: [RESULTS.md](RESULTS.md).

### 1. Evidence needs a model that reads it (FEVER dev, n = 10,000, macro-F1)

| Model | Macro-F1 |
|---|---:|
| TF-IDF + logistic regression, claim only | 0.578 |
| TF-IDF + logistic regression, claim + evidence | 0.573 |
| mDeBERTa verifier, 20k pairs, 1 epoch | 0.837 |
| mDeBERTa verifier, full FEVER, 2 epochs (3 seeds) | **0.903 ± 0.001** |

A bag of words gains nothing from evidence: it sees which words occur, not whether the evidence agrees
with the claim. The transformer gains 25–33 points.

### 2. Hindi training helps Hindi, and a matched control proves it (Task 1.2, 3 seeds)

| Hindi translated test (n = 399), macro-F1 | Stage 1 (English only) | + Hindi | + English control | Paired Δ |
|---|---:|---:|---:|---:|
| | 0.772 ± 0.017 | **0.826 ± 0.004** | 0.768 ± 0.015 | **+0.058 ± 0.012** |

The English control gets the same number of rows, labels and schedule, so the gain comes from the Hindi
text, not from extra training. FEVER dev doesn't drop (−0.002 ± 0.002).

### 3. Real fact-check data: the production verifier (Stage 3b, Task 1.3, 3 seeds)

28,761 Google Fact Check reviews (Alt News, Factly, Vishvas News, NewsMeter) paired with passages from
the fact-check articles. They were screened by an independent NLI model and split **by date and by
publisher**, never at random. Stage 3b continues training with a rehearsal mix that keeps all three
labels. It passed all five pre-registered criteria:

| Macro-F1 | Task 1.2 Hindi | **Stage 3b** | Matched control |
|---|---:|---:|---:|
| Fact-check test (later dates, n = 3,175) | 0.636 | **0.943 ± 0.004** | 0.624 |
| NewsMeter (publisher never seen in training, n = 2,769) | 0.585 | **0.914 ± 0.002** | 0.576 |
| FEVER dev | 0.898 | 0.898 ± 0.001 | 0.894 |
| Hindi translated test | 0.826 | 0.822 ± 0.010 | 0.838 |
| FEVER dev NEI recall | 0.857 | 0.876 ± 0.005 | 0.818 |

Sanity checks: shuffling the evidence costs 0.16–0.18 macro-F1, so the model uses it. Masking verdict
words ("false", "fake") costs at most 0.03, so it doesn't just read the verdict off the passage.

### 4. Serving (Task 3.1–3.6)

| | Result |
|---|---|
| ONNX export of the verifier (fp32) | 100% identical labels to PyTorch on FEVER, Hindi and fact-check sets; max probability diff 3e-5 |
| int8 quantisation | Passed the verifier's gates but was only 3% faster, so fp32 is served. The re-ranker's int8 failed its gate, so it stays on PyTorch |
| Latency on the live 2-vCPU host | Uncached **8.0 s p50 / 10.1 s p95** (one user); cached **≤ 3 ms p95** |
| Check log + feedback overhead | ~0.1 ms + ~0.5 ms per request; Postgres uses 41 MiB on the VM |

---

## Known limitations

This is a student project, and these are measured, not guessed (details in RESULTS.md):

1. **Same-topic passages get confident verdicts.** When the knowledge base holds a passage about the right
   people or event that doesn't address the claim, Stage 3b still gives a confident SUPPORTS/REFUTES 79% of
   the time. The relevance floor can't catch these, because they *are* on topic.
2. **Changed numbers are often missed:** a changed count is refuted 57% of the time, a changed year 70%.
3. **Small, static knowledge base.** Claims about recent events find no evidence and come back UNVERIFIED.
4. **X-Fact doesn't improve.** On the multilingual X-Fact benchmark, shuffled evidence scores *better*
   than real evidence, so no X-Fact gain can be claimed. Its evidence is web snippets that repeat the claim.
5. **X-Fact Hindi is unusable as a test set:** all 1,500+ Hindi claims are false (they come from two
   debunking sites), so a model scores 100% just by recognising Hindi. `evaluate.py` flags single-class test
   sets, and it's never reported as a result.
6. **Hindi training data is machine-translated** (NLLB-200), and the aggregation thresholds were set by hand
   (calibration, Task 1.6, is deferred).
7. **Uncached checks take ~8 s**, and a second simultaneous user waits for the first (one inference slot fits
   in 4 GB).

Model work was frozen on 2026-12-04 so the remaining time could go to a real deployment. Debiasing
(Task 1.4) and calibration (1.6) are deferred, with their plans kept in the roadmap.

---

## Using it

### Web page
<https://verifact-ritikesh.duckdns.org/>: paste a message, get a verdict per claim with the evidence and
its source. A static page (no framework, no third-party scripts, strict CSP). Each result can be rated 👍/👎.

### API
```bash
curl -X POST https://verifact-ritikesh.duckdns.org/verify \
  -H "content-type: application/json" \
  -d '{"text": "Chandrayaan-3 failed to land on the Moon."}'
```

| Method | Path | What it does |
|---|---|---|
| POST | `/verify` | `{"text": "..."}` → verdict, per-claim labels and evidence (source, URL, licence, scores), model versions, latency, `check_id` |
| POST | `/feedback` | `{"check_id", "rating": "up"\|"down", "reason", "comment"}`: one vote per check, within 24 h |
| GET | `/health`, `/version` | Readiness (models loaded, database) and exact model/code versions |
| GET | `/docs` | Interactive OpenAPI docs (spec also in [`docs/openapi.json`](docs/openapi.json)) |

Anonymous clients are rate-limited per IP (429 with `Retry-After`); trusted clients send `X-API-Key`.
Messages over 2,000 characters are refused (422).

### Telegram bot
Text-only, private chats. It's a small separate service (httpx + PyYAML, ~26 MB of memory) that calls the
same API with its own key, one check at a time, with a per-user limit (`src/verifact/bot/`).

---

## Quick start (local)

```bash
git clone https://github.com/the-rogue-developer/verifact && cd verifact
pip install -r requirements.txt
python -m pytest -q        # offline, CPU only, uses a tiny BERT fixture: no model downloads
ruff check .               # CI fails on lint
```

**Run the pipeline on the sample corpus** (with any trained verifier checkpoint):
```bash
python scripts/prepare_data.py corpus --docs data/sample/corpus_docs.jsonl --out data/corpus/passages.jsonl
python scripts/build_index.py --config configs/pipeline.yaml
python scripts/verify.py "सरकार 1 दिसंबर से सभी 500 के नोट बंद कर रही है" --set verifier.model_dir=PATH/TO/MODEL
streamlit run app/streamlit_app.py           # internal demo UI
```

**Run the API** (details: [docs/serving.md](docs/serving.md)):
```bash
pip install -r requirements-serving.txt
python scripts/export_onnx.py && python scripts/check_onnx_parity.py
PYTHONPATH=src uvicorn verifact.api.app:app --port 8000 --no-access-log      # http://localhost:8000/docs
```

**Or in Docker** (api + Redis; Postgres behind the `db` profile):
```bash
cp .env.example .env       # set HF_TOKEN to a READ-ONLY token for the model bundle
GIT_SHA=$(git rev-parse HEAD) docker compose up --build -d
curl localhost:8000/health
```
If your shell already has an `HF_TOKEN` (e.g. a write token), use `env -u HF_TOKEN docker compose up` so the
read-only one from `.env` is used.

---

## Training and reproducing the results

Training needs a GPU: use Google Colab or Kaggle (free T4). Everything else (baselines, BM25, tests,
evaluation of small sets) runs on a laptop. All training is config-driven (`configs/*.yaml`), with
overrides via `--set key=value`.

### Data

| Dataset | Use | How to get it |
|---|---|---|
| FEVER (gold evidence) | Stage 1 verifier | `scripts/prepare_data.py fever` (Hugging Face Hub; run with `--inspect` first) |
| Machine-translated FEVER | Hindi training and test | `scripts/translate_pairs.py` (NLLB-200 distilled 600M) |
| Google Fact Check reviews + articles | Stage 3 fact-check pairs | `scripts/fetch_factchecks.py` (free API key), screened by `scripts/score_factcheck_candidates.py` |
| X-Fact | Cross-dataset test only | `git clone https://github.com/utahnlp/x-fact data/raw/x-fact` (**never train on X-Fact Hindi**) |
| IndicClaimBuster | Optional Hindi/code-mixed set | Password-protected: request through the authors' Google form ([repo](https://github.com/pritampal98/indic-claim-buster)) |
| Wikipedia lead sections | Knowledge base | `scripts/fetch_wikipedia.py` with `data/wiki_topics_{en,hi}.txt` |
| IFND | Style baseline | Hugging Face dataset `rathore11/IndianNews` |

All data uses one JSONL format: `claim`, `evidence`, `label`, `lang`, `source` (`src/verifact/io.py`).
Labels live only in `src/verifact/labels.py`. Run `scripts/check_overlap.py` whenever a training set is
built: it removes training claims that match held-out claims (it removed 1,310 FEVER rows in Task 1.2).

### The training stages

```bash
# Baselines (CPU)
python scripts/train_tfidf.py --mode pair   --train data/processed/fever/train.jsonl --out artifacts/tfidf_pair.joblib
python scripts/train_tfidf.py --mode single --train data/processed/fever/train.jsonl --out artifacts/tfidf_claim.joblib

# Stage 1: English FEVER          Stage 2: + translated Hindi
python scripts/train.py --config configs/nli_fever.yaml
python scripts/train.py --config configs/nli_hindi.yaml

# Evaluate one model on many test sets (flags single-class sets; --two-way for sets without NEI)
python scripts/evaluate.py --model artifacts/nli_hindi/best --data A.jsonl B.jsonl --out results/x.json
```

| Run | Where | Guide |
|---|---|---|
| Quick Stage 1 + 2 | Colab | [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb) |
| Full 3-seed matrix (Stage 1, Hindi, English control) | Kaggle / Colab, resumable | [`notebooks/full_training.md`](notebooks/full_training.md) |
| Fact-check data, Stage 3 and Stage 3b | Kaggle | [`notebooks/factcheck_training.md`](notebooks/factcheck_training.md), `kaggle_factcheck_stage3b.ipynb` |

Tips: mDeBERTa-base at 256 tokens on a T4 takes ~1.5–2 h per 60k examples; if fp16 gives `nan`, set
`train.fp16=false`. Save `artifacts/` to Drive, since Colab deletes local files. transformers 5 loads the
checkpoint as fp16, so the code calls `model.float()` after loading: don't remove it.

### Experiment tracking and provenance

```bash
python -m pip install -r requirements-tracking.txt
export MLFLOW_ALLOW_FILE_STORE=true          # PowerShell: $env:MLFLOW_ALLOW_FILE_STORE = "true"
python scripts/train.py --config configs/nli_fever.yaml --set tracking.enabled=true
mlflow ui --backend-store-uri ./mlruns       # http://127.0.0.1:5000
python scripts/hash_data.py [--verify]       # SHA-256 manifest of data/ (or artifacts/)
```
Each run records its resolved config, Git commit and dirty state, package versions, dataset hashes,
metrics, confusion matrices and loss curve. Evaluations link back to the training run through
`verifact_run.json` next to the checkpoint.

### Tuning the retrieval relevance floor

```bash
python scripts/build_relevance_set.py fever && python scripts/build_relevance_set.py kb
# label data/relevance/kb_pairs_to_label.csv (relevant = yes/no), then:
python scripts/tune_relevance.py && python scripts/compare_relevance.py
```
The floor was enabled at `min_rerank_score: -0.37` only after the comparison showed no correct demo verdict
regressing. Full procedure: RESULTS.md, "Retrieval relevance floor".

---

## Deployment

```
merge to main → CI: ruff, pytest, images built natively on amd64 + arm64, smoke tests, no-secrets scan
             → image pushed to GHCR (sha-<commit>)
             → deploy workflow → Tailscale → ssh (forced command: deploy.sh only)
internet ──443──▶ Caddy (HTTPS, web page, security headers) ──▶ FastAPI ──▶ Redis (cache, rate limits)
                                                                    ├──▶ Postgres (check log, feedback; private network)
                                         Telegram bot ──────────────┘   Azure B2als_v2: 2 vCPU, 4 GB, Central India
```

- **No model weights or secrets in the image.** The pinned model bundle is downloaded from a private Hub
  repo on first start with a read-only token, passed as a secret *file*. CI scans every image file and layer
  for secrets.
- **Health-gated rollback.** A release that isn't healthy in time, or crash-loops, is replaced by the previous
  commit automatically, and the workflow goes red.
- **SSH only over Tailscale.** Only ports 80/443 are open to the internet, not even port 22 for CI.
- **ONNX Runtime** serves the verifier; the re-ranker stays on PyTorch (chosen by pre-registered parity
  gates, then latency). Redis caches verdicts for 24 h, keyed on the cleaned message and the model version.
- **Postgres** stores an INSERT-only check log (no text) and opt-in feedback. Migrations are expand-only and
  checksummed. Nightly retention and verified backups run on a systemd timer.

Setup from scratch: [docs/deploy.md](docs/deploy.md). Runbook and incidents: [docs/operations.md](docs/operations.md).

---

## Repository layout

```
src/verifact/
  preprocess/    cleaning, language ID (en / hi / hi-Latn), claim extraction
  retrieval/     corpus chunking, BM25, dense FAISS, RRF hybrid + cross-encoder re-ranker
  models/        transformer fine-tuning (NLI, style BERT, claim detector) and inference
  pipeline/      end-to-end pipeline, verdict aggregation, builder from config
  baselines/     TF-IDF + logistic regression
  data/          loaders: FEVER, X-Fact, fact-check articles, tables, machine translation, debiasing patterns
  eval/          metrics, relevance tuning, challenge sets, evidence diagnostics
  experiments/   MLflow tracking, manifests, resumable training matrices, fact-check data building
  serving/       ONNX export, ONNX backends, parity gates, model-bundle loader
  api/           FastAPI app, cache, rate limits, privacy-safe JSON logs
  store/         Postgres check log, feedback, background writer
  privacy/       PII scrubber (phones, emails, links, handles, UPI, Aadhaar, PAN)
  bot/           Telegram bot (long polling, own small image)
  labels.py, io.py, config.py
scripts/         CLI entry points: prepare_data, fetch_*, train*, evaluate, build_index, verify,
                 export_onnx, check_*, measure_*, run_loadtest, tune_relevance, ...
configs/         YAML for every model, the pipeline, serving, the bot and each experiment
web/             static web page (HTML/CSS/JS, no build step)
deploy/          production compose, Caddyfile, deploy.sh, migrations, systemd timer
app/             Streamlit demo
notebooks/       Colab and Kaggle training notebooks and guides
loadtest/        Locust load test
tests/           51 offline test files (CPU, no downloads), plus Docker tests run in CI
results/         evaluation and measurement JSON referenced from RESULTS.md
docs/            serving, deployment, operations, M4 plan, OpenAPI spec
```

---

## Project status

| Phase | Task | Status |
|---|---|---|
| 1 | 1.1 Experiment tracking and reproducibility | ✅ |
| 1 | 1.2 Full-scale, 3-seed training with a matched control | ✅ |
| 1 | 1.3 Real fact-check training data (Stage 3b = production verifier) | ✅ |
| 1 | 1.4 Debiasing | Step A done (challenge sets); training deferred |
| 1 | 1.5 Retrieval relevance floor | ✅ |
| 1 | 1.6 Calibration | Deferred |
| 2 | Production retrieval, bigger KB, claim matching, OCR, more languages, explanations | Deferred at the model freeze |
| 3 | 3.1 Serving API (FastAPI, ONNX, Redis, load test) | ✅ |
| 3 | 3.2 Docker + CI/CD (amd64 + arm64) | ✅ |
| 3 | 3.3 Data store and feedback loop (Postgres) | ✅ |
| 3 | 3.4 Channels: web page ✅, Telegram bot ✅, WhatsApp, Chrome extension | In progress |
| 3 | 3.5 Monitoring and MLOps | Planned |
| 3 | 3.6 Hosting on Azure, auto-deploy with rollback | ✅ (warm-up and host parity pending) |

---

## Documentation map

| File | What's in it |
|---|---|
| [ROADMAP.md](ROADMAP.md) | Every task with acceptance criteria and status |
| [RESULTS.md](RESULTS.md) | Every result with provenance, plus the analysis of why the models fail where they do |
| [docs/serving.md](docs/serving.md) | API endpoints, running locally and in Docker, design notes |
| [docs/deploy.md](docs/deploy.md) | Setting up the Azure VM, Tailscale, Caddy, bot and database step by step |
| [docs/operations.md](docs/operations.md) | Runbook: deploys, rollbacks, logs, database, incidents |
| [docs/plans/m4.md](docs/plans/m4.md) | The approved data store and feedback design |
| [CLAUDE.md](CLAUDE.md) | Project rules for contributors and coding agents |

## Privacy

What the live site (web page, Telegram bot, API) keeps, and for how long. Details: the page's "Your
data" note, the bot's `/start`, [`docs/plans/m4.md`](docs/plans/m4.md) and
[`docs/operations.md`](docs/operations.md) ("Database").

- **Every check:** the message is checked in memory and never written to disk or to a log. Its claims and
  the result stay in the server's cache for 24 hours. A record of the check is kept for 1 year, with the
  time, the result, the labels and the evidence passages' IDs. It holds no text and no IP address: the
  message appears only as a keyed fingerprint (HMAC) that can't be turned back into text.
- **Only when someone rates a result (👍/👎):** the check's claims and the optional comment are stored
  for 180 days, with phone numbers, emails, links, @handles and ID numbers (Aadhaar, PAN, UPI) removed
  first. The rating itself, without text, is kept for 1 year. The project's author reviews the votes on
  a laptop, in a folder outside this repository.
- **Training:** claims accepted in that review may become training examples for the next model. Training
  runs on **Google Colab** or **Kaggle** (their GPUs), so those accepted examples are uploaded there for
  the training run, under Google's and Kaggle's own terms. Nothing else from the site is ever uploaded.

## Acknowledgements

Datasets: FEVER (Thorne et al., 2018), X-Fact (Gupta & Srikumar, 2021), IndicClaimBuster (Pal et al., 2025),
IFND (Sharma & Garg, 2021), MultiClaim (Pikuliak et al., 2023); fact-checks via the Google Fact Check Tools API
from Alt News, Factly, Vishvas News and NewsMeter; Wikipedia (CC BY-SA 4.0).
Pretrained models: mDeBERTa-v3, multilingual-E5, mMiniLM cross-encoder (mMARCO), NLLB-200, MuRIL.
Background on the biases measured here: Schuster et al. (2019) on FEVER claim-only cues, McCoy et al. (2019)
on NLI lexical-overlap heuristics.
