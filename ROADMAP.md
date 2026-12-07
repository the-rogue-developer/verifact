# VeriFact — Project Context and Development Roadmap

> **For the coding agent reading this:** this file explains what VeriFact is, what already works, what the known problems are, and what to build next, in order. Read it fully before changing code. Read the repo's `README.md`, `CLAUDE.md` and `RESULTS.md` too; where this file and the code disagree, **the code is the source of truth**. Tell the maintainer about the mismatch instead of guessing.

---

## 1. What VeriFact is

VeriFact is an **evidence-based fact verification system** for short messages (WhatsApp-style forwards, headlines) written in **English, Hindi (Devanagari) and Hinglish (Hindi in Roman script)**.

It does **not** classify a message as fake or real from its writing style. It works like a fact-checker:

1. Cleans the message and detects its language.
2. Extracts the check-worthy factual claims.
3. Retrieves evidence for each claim from a knowledge base.
4. Uses a fine-tuned NLI model to decide whether the evidence **SUPPORTS** or **REFUTES** the claim, or gives **NOT ENOUGH INFO**.
5. Combines the per-claim results into a message verdict (**TRUE / FALSE / PARTLY VERIFIED / UNVERIFIED**) and shows the key evidence with its source.

Started as a B.Tech minor project at BIT Mesra (Nov 2026). The next goal is to turn it into a deployed, real-world system.

- Repo: `github.com/the-rogue-developer/verifact`
- Maintainer: Ritikesh Kunwar

---

## 2. Current architecture

```
message
  → preprocess/clean.py        NFC normalise; strip URLs, @mentions, emojis, forwarding boilerplate (EN/HI/Hinglish); keep matras and the danda (।)
  → preprocess/langid.py       en | hi | hi-Latn (Devanagari ratio ≥ 1/3 → hi; romanised Hindi function words → hi-Latn)
  → preprocess/claims.py       heuristic sentence filter by default, at most 5 claims; an optional check-worthiness
                               model can be plugged in via claim_detector.model_dir (null: none trained yet)
  → retrieval/
       bm25.py                 BM25 (k1=1.5, b=0.75); whitespace/punctuation tokenizer, not \w, so Hindi matras survive
       dense.py                intfloat/multilingual-e5-base + FAISS IndexFlatIP; "query: " / "passage: " prefixes
       hybrid.py               reciprocal rank fusion (k=60) of the top 50 from each retriever
                               → cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 re-rank → top 3 passages
  → models/classifier.py       mDeBERTa-v3-base NLI: input "[CLS] claim [SEP] evidence [SEP]", 3-way softmax
  → pipeline/aggregate.py      rank weights 0.7^(r-1); REFUTES checked first (weighted score ≥ 0.6), then SUPPORTS ≥ 0.6, else NEI
                               message: any REFUTES → FALSE; all SUPPORTS → TRUE; SUPPORTS + NEI → PARTLY VERIFIED; else UNVERIFIED
                               style fallback: if all claims are NEI and a style classifier is configured (style.model_dir,
                               null by default) with P(fake) ≥ 0.7, the UNVERIFIED verdict gets a caution note
  → app/streamlit_app.py       demo UI
```

### Repo layout (verify against the actual repo)

```
src/verifact/
  labels.py, io.py, config.py
  data/        xfact.py, fever.py, tabular.py, translate.py
  preprocess/  clean.py, langid.py, claims.py
  baselines/   tfidf.py
  models/      train_classifier.py, classifier.py
  retrieval/   corpus.py, bm25.py, dense.py, hybrid.py
  pipeline/    aggregate.py, pipeline.py, build.py
  eval/        metrics.py
scripts/       prepare_data.py (fever | hindi | style | corpus), fetch_factchecks.py, fetch_wikipedia.py,
               train.py, train_tfidf.py, evaluate.py (--two-way), build_index.py, verify.py, run_demo.py,
               translate_pairs.py, check_overlap.py, run_colab.sh, run_colab_hindi.sh, run_kaggle_translate.sh
configs/       nli_fever.yaml, nli_hindi.yaml, style_bert.yaml, claim_detector.yaml, pipeline.yaml
app/           streamlit_app.py
notebooks/     colab_quickstart.ipynb, colab_experiments.ipynb (logged Colab runs), demo_setup.md
data/          sample/ (small corpus, NLI and demo-forward files for tests and the demo),
               wiki_topics_en.txt, wiki_topics_hi.txt (Wikipedia titles for fetch_wikipedia.py)
tests/         offline pytest suite (incl. test_fp16_checkpoint.py; tiny-model end-to-end training test)
```

Key config: `configs/pipeline.yaml`. Corpus at `data/corpus/passages.jsonl` (rows need unique `id` and `text`, optional `title`/`source`/`url`); index at `artifacts/index`; verifier at `artifacts/nli_hindi/best`.

### Training setup
- **Stage 1:** mDeBERTa-v3-base on 20,000 FEVER pairs (`copenlu/fever_gold_evidence`), 1 epoch, fp16, class-weighted cross-entropy, seed 42. 625 steps, about 6.5 min on a Colab T4. These are `--set` overrides in `scripts/run_colab.sh`; the defaults in `configs/nli_fever.yaml` are `max_train: 60000` and 2 epochs.
- **Stage 2 (Hindi):** 3,999 FEVER pairs machine-translated with NLLB-200 distilled 600M (3,000 Hindi claim + English evidence, 999 fully Hindi), plus 2,000 English FEVER rows mixed in (train 5,401 / dev 199 / test 399), 2 epochs, learning rate 1.5e-5. The 2 epochs are a `--set` override in `scripts/run_colab_hindi.sh`; `configs/nli_hindi.yaml` defaults to 4. Splits are grouped by the original English claim, and the English originals of dev/test claims are dropped from the mixed-in FEVER rows, so the Hindi train and test sets share no claims.

### Gotchas already solved (do not reintroduce)
- transformers 5 loads the fp16 mDeBERTa checkpoint as fp16, which breaks AMP ("Attempting to unscale FP16 gradients"). **Call `model.float()` after `from_pretrained`**, both in training and in the Verifier.
- Use `truncation="longest_first"`. Evidence-only truncation crashes on X-Fact claims that exceed the max length by themselves.
- transformers 5 removed `warmup_ratio`; compute `warmup_steps` instead.
- Streamlit in Colab needs `--server.enableCORS false --server.enableXsrfProtection false` and `output.serve_kernel_port_as_iframe(8501)`.
- **X-Fact Hindi is 100% "false"** (two debunking sources), so a model can score 100% on it just by recognising Hindi. **Never train on it**; use it only for REFUTES recall. `evaluate.py` warns on single-class test sets; keep that check.

---

## 3. Current results (baseline to beat)

| Evaluation | Model | Accuracy | Macro-F1 |
|---|---|---|---|
| FEVER dev (10,000, 3-way) | TF-IDF + LR, claim only | 0.576 | 0.578 |
| FEVER dev | TF-IDF + LR, claim + evidence | 0.582 | 0.573 |
| FEVER dev | mDeBERTa stage 1 | 0.836 | 0.837 |
| FEVER dev | mDeBERTa stage 2 | 0.850 | 0.850 |
| Hindi translated test (n=399) | stage 1, zero-shot | 0.769 | 0.767 |
| Hindi translated test | stage 2 | 0.807 | 0.804 |
| X-Fact test, 3-way | stage 1 | 0.358 | 0.287 |
| X-Fact test, 2-way | stage 1 | 0.421 | 0.341 (predicts S 2,586 / R 187) |
| X-Fact OOD, 2-way | stage 1 | 0.256 | 0.226 |
| X-Fact, in-domain reference | TF-IDF claim + evidence trained on X-Fact | 0.752 | 0.748 |
| X-Fact Hindi, REFUTES recall (2-way) | stage 1 → stage 2 | 4/149 → 2/149 | — |

Sources: the TF-IDF and stage-1 rows are logged in `RESULTS.md`. The stage-2 rows, the Hindi translated-test rows and the X-Fact Hindi recall come from the logged output of `scripts/run_colab_hindi.sh` in `notebooks/colab_experiments.ipynb`; they are not in `RESULTS.md` yet.

Knowledge base: **1,781 passages** from 493 documents (390 English and 70 Hindi Wikipedia lead sections, plus 33 demo documents), 120-word chunks with 30-word overlap.

Demo: 6 of 7 single-claim tests correct (logged in `notebooks/colab_experiments.ipynb`; the miss is "Water boils at 50 degrees Celsius", which came back UNVERIFIED).

### Known weaknesses (these drive the roadmap)
1. **Lexical overlap bias:** on real fact-checks the model predicts SUPPORTS about 93% of the time, because the evidence snippets repeat the claim.
2. **Indirect denials:** "the RBI has not announced any such plan" reads as NEI, not REFUTES. FEVER only teaches direct contradiction.
3. **Numeric reasoning:** "water boils at 50 °C" is not refuted by "100 °C".
4. **Relevance floor is one global threshold:** the floor (`min_rerank_score: -0.37`, Task 1.5) removes unrelated passages, but relevant Hinglish passages score much lower than English ones, so some Hinglish evidence may be dropped.
5. **Tiny, static knowledge base**, so newer claims get no evidence.
6. Hindi training data is machine-translated; results come from one seed; there is no control run for stage 2; the claim extraction rules and aggregation thresholds were set by hand.

---

## 4. Roadmap

Work through the phases in order. Each task has **acceptance criteria**. A task is done only when its criteria pass and the tests are green.

> **Model freeze (2026-12-04).** Model performance is frozen at the Stage 3b seed 2026 verifier so that the remaining time goes to Phase 3 (a real, live deployment). Tasks 1.4 and 1.6 and all of Phase 2 are **deferred**, not dropped: their plans and acceptance criteria stay below, unchanged. The Task 1.4 challenge sets and before scores are recorded in `RESULTS.md` as known limitations of the deployed model.

### Phase 1: Short term (fix the known weaknesses, make the results trustworthy)

**1.1 Experiment tracking and reproducibility**
- [x] Local MLflow tracking for transformer and TF-IDF training and evaluation, with config, Git commit, data fingerprints, metrics, and confusion matrices. Transformer runs also log step-by-step training loss.
- [x] SHA-256 manifests for `data/` and `artifacts/` via `scripts/hash_data.py`.
- [x] New tracked runs have a config, commit, and data version.
- [ ] Historical `RESULTS.md` rows still need exact original inputs and checkpoint versions to meet the retrospective acceptance criterion. See the provenance note in `RESULTS.md`.

**1.2 Full-scale, multi-seed training**
- [x] Implement the resumable two-epoch full-eligible FEVER matrix for seeds 42, 13 and 2026, with matched Hindi and English-control arms and offline checks.
- [x] Add the supported [Kaggle and Colab cells](notebooks/full_training.md), evaluation matrix, and partial results reports.
- [x] Run all three T4 seeds and add the full results to `RESULTS.md`, including paired control differences (2026-12-02).

**1.3 Real fact-check training data**
- [x] Extend `scripts/fetch_factchecks.py` to pull Google Fact Check Tools API results for English and Hindi, with publisher, rating and URL. Map the ratings to S/R with an explicit, configurable mapping table.
- [x] Add IndicClaimBuster loading behind a flag (the data is gated, so the code must work without it).
- [x] Build a fact-check-style training set: the claim plus a passage from the fact-check article.
- [x] Split by **publisher and time**, not randomly, to avoid leakage.
- [x] New stage-3 config `configs/nli_factcheck.yaml`; X-Fact 2-way macro-F1 and X-Fact Hindi REFUTES recall are both reported before and after (2026-12-04). Stage 3 forgot NEI; the Stage 3b rehearsal mix (`configs/nli_factcheck_rehearsal.yaml`) passes all five success criteria on 3 seeds and is the production verifier. The X-Fact gains fail the shuffle check; see `RESULTS.md`.

**1.4 Debiasing data** (deferred at the model freeze, after Step A)
- [x] Step A: paired challenge sets (same-topic NEI, numbers/dates, indirect denial, repeat-then-debunk) and before scores for Stage 3b and Task 1.2, recorded in `RESULTS.md` as known limitations. The 80-row spot check was not completed.
- [ ] Step B (debiasing training data) and Step C (Stage 4 training): deferred.
- Generate contrastive pairs: (a) evidence that repeats the claim verbatim and then debunks it, labelled REFUTES; (b) numeric perturbations (changed numbers, dates, units) with the correct label; (c) indirect-denial templates ("no such announcement", "the claim is baseless") labelled REFUTES.
- Add an evaluation slice for each bias type in `eval/` (overlap-bias slice, numeric slice, denial slice).
- Teach fact-check-style NEI without the low-overlap shortcut (same-topic, high-overlap unrelated passages). Stage 3b calls only ~10% of fact-check claim + unrelated-passage pairs NEI, and gives verdicts on 75% of the same-topic irrelevant KB passages that pass the relevance floor (see `RESULTS.md`).
- ✅ Pre-registered, paired by seed against Stage 3b (X-Fact is reported but not judged, since its evidence failed the shuffle check in Task 1.3). Challenge sets are judged on English + Hindi combined, with Wilson 95% intervals; each language is reported separately but not judged.
  1. The same-topic NEI and numbers/dates challenge sets improve over Stage 3b and over the matched control. The indirect-denial and repeat-then-debunk sets are no-regression guards: ≥ Stage 3b − 0.02 macro-F1 on all pairs and on the affirmative-correction pairs (Stage 3b already scores ~0.98 there).
  2. The same-topic confident-verdict rate (gold NEI predicted SUPPORTS/REFUTES with p ≥ 0.6) is ≤ 0.40 on the same-topic set's NEI half, AND SUPPORTS/REFUTES recall on its own-evidence half is ≥ 0.90; ≤ 0.50 (soft) on the 52 kept-irrelevant KB pairs.
  3. No blanket abstention: SUPPORTS/REFUTES recall on test_time stays within 0.05 of Stage 3b.
  4. test_time and NewsMeter macro-F1 within 1.5 points of Stage 3b.
  5. FEVER dev and Hindi test macro-F1 and NEI recall within 2 points of Stage 3b.
- Follow-up (not in Task 1.4): hard indirect denials that the NLI screen misses (the 606 / 633 "no contradiction" windows in the denial / repeat-then-debunk screens, e.g. the "1 December" forward) need a hand-labelled set.

**1.5 Retrieval relevance floor**
- [x] Add the optional cross-encoder score floor, explicit abstention reason, and offline tests that check the verifier is skipped.
- [x] Add FEVER-style and KB tuning workflows and an eight-claim before/after comparison.
- [x] Label the full-KB export, record the tuned results, and verify that no correct demo verdict regresses before enabling a floor by default. Enabled at `min_rerank_score: -0.37`; see `RESULTS.md`. Per-language thresholds are left to 1.6.

**1.6 Calibration and threshold tuning** (deferred at the model freeze)
- Fit temperature scaling on the dev set; tune the 0.6 thresholds and the 0.7 rank decay with a small grid search on a held-out set.
- ✅ Report the expected calibration error before and after; tuned values go in config, not code.

### Phase 2: Medium term (more capability) (deferred at the model freeze)

Phase 3 goes ahead without Phase 2. Where Phase 3 mentions a Phase 2 component (image input, Qdrant/OpenSearch, the ingestion worker), the deployment uses what exists now: text input, FAISS + rank_bm25, and no worker.

**2.1 Production retrieval backend**
- Put retrieval behind an interface (`Retriever` protocol) and add backends: **Qdrant** (dense) and **OpenSearch** (BM25). Keep FAISS and rank_bm25 as the default local backend.
- Incremental indexing: add or update documents without a full rebuild.
- ✅ Same top-k results on the 1,781-passage corpus across backends (within tolerance); integration tests run with docker-compose.

**2.2 Bigger, fresher knowledge base**
- Ingestion jobs: full English and Hindi Wikipedia (lead sections first, then full articles), fact-check sites (Alt News, BOOM, Factly, PIB Fact Check) via RSS/API or scraping that respects robots.txt and each site's terms, and the Google Fact Check API.
- Each document stores `source`, `url`, `published_at`, `language` and `fetched_at`.
- Orchestrate with **Prefect** (or Airflow): fetch → clean → chunk → embed → upsert.
- ✅ Daily scheduled run; documents are de-duplicated; the corpus size is logged per source.

**2.3 Existing fact-check matching (claim matching)**
- Before verifying, search an index of already fact-checked claims (multilingual embedding similarity). If there's a strong match, return that fact-check's verdict and link directly.
- ✅ The response says whether the verdict came from a matched fact-check or from fresh verification.

**2.4 Trained claim detector**
- Train a check-worthiness classifier (ClaimBuster / CLEF CheckThat! data, plus translated Hindi). Wire it through `claim_detector.model_dir`, with the heuristic as fallback.
- ✅ Precision and recall reported against the heuristic on a labelled sample of forwards.

**2.5 More Indian languages**
- Add bn, ta, te, mr (and their romanised forms where relevant): language ID, cleaning rules, NLLB translation of the training data, and per-language test sets.
- ✅ Per-language metrics table; no regression on en/hi/hi-Latn.

**2.6 OCR for screenshot forwards**
- Accept images: PaddleOCR or Tesseract (with the `hin` language pack) → text → the existing pipeline.
- ✅ Works on a test set of real forward screenshots; OCR confidence is shown to the user.

**2.7 Natural-language explanations**
- Generate a one-sentence explanation from the claim, the key evidence and the verdict (a small instruction-tuned LLM or templates). The explanation must quote only text from the evidence.
- ✅ Checks that every explanation is grounded in the retrieved evidence; no explanation is shown for UNVERIFIED.

### Phase 3: Long term (real-world deployment)

**3.1 Serving API** (M1, done 2026-12-05; see `docs/serving.md` and `RESULTS.md`)
- [x] FastAPI service: `POST /verify` (text only; image input is a Phase 2 item) → JSON with the verdict, the per-claim results, the evidence, the sources and licences, the model version and the latency. Also `GET /health` and `GET /version`. Rate limits, input limits, optional API keys, CORS, JSON logs that never contain the message text.
- [x] Export the verifier and re-ranker to **ONNX** and quantise them to int8 for CPU serving; keep a PyTorch fallback. Chosen per model by pre-registered parity gates, then latency: the verifier serves **ONNX fp32** (int8 passes every gate but is only 3% faster), and the re-ranker stays on **PyTorch** (int8 fails the floor-flip gate; ONNX fp32 is slower than PyTorch at 50 pairs per claim).
- [x] **Redis** cache keyed on the normalised message hash plus the model key (in-process fallback).
- [x] p95 latency target on CPU defined and measured; an OpenAPI spec is generated; load test with Locust.
  **Restated target** (the planned 3.0 s uncached was not met without changing the frozen pipeline): uncached **~7.5 s p50 / 9.2 s p95 at 2 concurrent requests** on a 12-vCPU laptop; cached **≤ 16 ms p95**. To be re-measured on the deployment host in M3. The free hosts under consideration have 2–4 vCPUs, so uncached latency there will likely be much worse.
- [x] M1.5 (before M3): make the re-rank depth, a dense-extras union and the cross-encoder `max_length` configurable, and measure the latency and quality trade-off. **Result: 50 / 512 stays.** Every smaller setting loses 4–7 relevant cross-lingual passages (limit 1), which dense retrieval ranks 11–31. The options stay configurable for the M3 host. See `RESULTS.md`, "Re-rank depth (M1.5)".

**3.2 Containerisation and CI/CD** (M2, API part done 2026-12-06; see `docs/serving.md` and `RESULTS.md`)
- [x] API Dockerfile (Python 3.12, CPU-only torch, non-root, no weights or secrets in the image; amd64 + arm64). The model bundle is pinned to a Hub commit in the image and downloaded on first start, only the files the config serves.
- [x] `docker-compose.yml`: api + redis; postgres behind the `m4` profile. HF_TOKEN is a secret file, not an environment variable.
- [x] GitHub Actions: lint (ruff), tests, image build on native amd64 and arm64 runners with a smoke test and a no-secrets check; push to GHCR on main. Actions pinned to commit SHAs (Dependabot updates them).
- [ ] Later: worker (ingestion) and app Dockerfiles with their tasks (2.2, 3.4); qdrant/opensearch with 2.1; type check (mypy); deploy to staging with the M3 host.
- ✅ One command brings the stack up locally (`docker compose up`); CI runs on every pull request.

**3.3 Data store and feedback loop** (M4; plan and decisions: `docs/plans/m4.md`)
- **PostgreSQL**: messages (hashed, with PII removed), claims, verdicts, evidence ids, model version, user feedback (correct/incorrect plus an optional comment).
  - [x] **Database and check log** (M4, PR A): Postgres 19 behind the `db` profile (off until `docs/deploy.md`
    step 12), INSERT-only app role on a private network, expand-only checksummed migrations run by
    `deploy.sh`, a background writer that never delays or fails a request, nightly retention (1 year) and
    checked backups (7 days), `"database"` in `/health`. **Refinement of the plan:** messages are stored as
    an HMAC (keyed), not a plain hash, which a guess could confirm; the check log keeps no claim text at
    all (labels and passage ids only), so it needs no PII scrubbing. Overhead: ~0.1 ms per request, ~18 MB
    of API memory, ~30 MiB for Postgres (`RESULTS.md`, M4).
  - [x] **Feedback loop** (M4, PR B): 👍/👎 per check with a reason (web page and bot; a comment on the
    page), stored only when given, next to a consent line. Claims and comment scrubbed first (phone
    numbers, emails, links, @handles, UPI, Aadhaar, PAN → visible placeholders), text kept 180 days, the
    rating 1 year. The API's role may add and replace votes but never read them (column grants).
    **Deviation from this item: names are kept.** In fact-checking the named person is the claim ("X
    died"); removing names would make the item useless for review and training. Mitigations: consent,
    storage only for rated checks, the 180-day limit, and the review (`docs/plans/m4.md`, "PR B").
- [x] Feedback becomes a labelled queue for review: `deploy.sh export-feedback` → the laptop's private
  folder outside the repo → `deploy.sh review accepted|rejected <ids>`. Reviewed items go into the next
  training set (to do with the next training task: read them from `VERIFACT_PRIVATE_DIR`).
- ✅ A privacy note in the README; phone numbers and names are removed before anything is stored.

**3.4 User channels** (M5)
- [x] **Web page** at <https://verifact-ritikesh.duckdns.org/> (M5, PR A). **Deviation from the plan:** a static
  page (HTML/CSS/JS in `web/`, served by Caddy from the API's origin) instead of a Next.js app. The 4 GB VM
  has no room for another always-on server, and Caddy already serves files. Anonymous client, strict CSP,
  no third-party resources; the anonymous limit is now 5/minute, 200/day per IP (carrier-grade NAT).
- [x] **Telegram bot** (M5, PR B): long polling, its own small image (httpx + PyYAML, ~26 MB of memory) and API
  key, one API call at a time, a per-user limit, private chats, text only for now (screenshots need OCR,
  Phase 2.6). Off by default; turned on by hand on the server (`docs/deploy.md` step 11). Fix after the
  first enable took the site down (2026-12-07): secrets as files, bot started only after the API is
  healthy, and a CI test with the real compose file (`docs/operations.md`, incident).
- [ ] **WhatsApp tipline** through the WhatsApp Business Cloud API (needs Meta business verification; billed per conversation).
- [ ] **Chrome extension** (Manifest V3) that checks selected text.
- ✅ Each channel calls the same API; rate limiting and abuse protection are in place.

**3.5 Monitoring and MLOps**
- Prometheus metrics (requests, latency, verdict distribution, cache hit rate) with Grafana dashboards.
- **Evidently** for drift in input language mix, topics and verdict distribution; alert when SUPPORTS share or UNVERIFIED rate jumps.
- A model registry (MLflow): staging and production models; shadow-test a new model before promoting it.
- ✅ A dashboard exists; a drift report runs weekly; a model can be rolled back with one config change.

**3.6 Hosting**
- Start: Hugging Face Spaces, Render or a single cloud VM (student credits).
  M3 (live since 2026-12-06 at <https://verifact-ritikesh.duckdns.org>): one Azure for Students VM
  (B2als_v2: 2 vCPU, 4 GB), Caddy + DuckDNS, SSH only over Tailscale, deploy on merge with
  health-gated rollback; see `docs/deploy.md` and `RESULTS.md`. HF Docker Spaces were ruled out:
  they now need a paid plan.
  - [x] Production compose, Caddyfile, `deploy.sh` (rollback), deploy workflow, `run_loadtest.py --url`
  - [x] Server set up and first deploy; auto-deploy from `main` green; UptimeRobot on `/health`
    (2026-12-06). Fixed from the first real deploy: `deploy.sh` now runs from `/opt/verifact`
    whatever the caller's directory; the GitHub environment is `verifact-production`; Caddy's access
    log no longer records the `X-API-Key` header. Runbook: `docs/operations.md`.
  - [x] Latency re-measured on the host, from the laptop through the internet, Caddy and TLS
    (`results/serving/loadtest_azure*.json`, `RESULTS.md`): uncached 8.0 s p50 / 10.1 s p95 server-side
    at 1 user, cached ≤ 3 ms p95; anonymous 3/minute limit returns 429 as configured (raised to
    5/minute in M5).
  - [ ] Follow-up: warm the models up before reporting healthy. After an idle restart, the first two
    uncached requests on the host timed out (504 at 30 s), and latency settled at ~9 s only after a
    few requests (2026-12-06, `RESULTS.md`, M5).
  - [ ] ONNX parity on the host (FEVER dev + Hindi test only, `deploy/parity.sh`, run by hand on the VM)
  - [ ] Follow-up: share one ONNX session between inference slots (ONNX Runtime allows concurrent
    runs), so 2 concurrent requests fit in ~3.3 GB instead of ~4.5 GB; then revisit
    `max_concurrent_inference` on the host.
- Scale: Kubernetes (GKE/EKS) with autoscaling, a managed Postgres and a managed vector DB.
- ✅ Infrastructure written as code (Terraform or Helm charts) once on Kubernetes.

**3.7 Research extensions (optional)**
- Compare the trained verifier with a retrieval-augmented LLM verdict, and try a hybrid (the LLM explains, the verifier gives a calibrated verdict).
- Live web search for breaking-news claims that the knowledge base can't cover yet.
- Multimodal checks (whether an image is out of context or edited).

---

## 5. Target tech stack

| Layer | Now | Target |
|---|---|---|
| Models | PyTorch, HF Transformers, Sentence-Transformers | + ONNX Runtime (int8), optional Triton or vLLM |
| Retrieval | rank_bm25, FAISS flat | OpenSearch (BM25), Qdrant (vectors), Redis cache |
| Data pipelines | scripts | Prefect/Airflow, Scrapy, Google Fact Check API |
| Storage | JSONL files | PostgreSQL + object storage for artifacts |
| Serving | Streamlit demo | FastAPI + Docker; Streamlit kept as an internal demo |
| Channels | — | Telegram bot, WhatsApp Cloud API, Next.js web, Chrome extension |
| OCR | — | PaddleOCR / Tesseract (hin) |
| MLOps | YAML configs, seed 42 | MLflow/W&B, DVC, GitHub Actions, Prometheus + Grafana, Evidently |
| Hosting | Google Colab | HF Spaces/Render → Kubernetes |

---

## 6. Rules for the agent

- **Never commit** model weights, datasets, `.env` files, API keys or tokens. Use `.env` + `.env.example`; keep them in `.gitignore`.
- **Keep the offline test suite passing** (`pytest`), and add tests for every new module. Tests must not need the network or a GPU; mock external APIs.
- **Do not change the evaluation protocol silently.** If a metric or a split changes, update `RESULTS.md` and say why.
- **Never train on X-Fact Hindi** or on any test split. Run `scripts/check_overlap.py` (or its extended form) whenever a new training set is built.
- Keep everything configurable through `configs/*.yaml`; no magic numbers in code.
- Keep the CPU-only path working (laptop demo) even after the GPU and serving work.
- Respect the terms of use and robots.txt of every scraped source; store the source URL with every document.
- Make small, reviewable pull requests, one roadmap task each, with a short summary and before/after metrics where relevant.
- If something in this file conflicts with the code, **stop and report it**; do not guess.

---

## 7. Suggested first prompt for the agent

> Read `ROADMAP.md`, `README.md`, `CLAUDE.md` and `RESULTS.md`, then explore the repo. Summarise the current architecture in under 20 lines and list any mismatches between `ROADMAP.md` and the code. Then propose a plan for **Phase 1, Task 1.1** (experiment tracking), listing the files to create or change, and wait for my approval before writing code.
