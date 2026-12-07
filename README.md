# VeriFact: Evidence-Based Multilingual Fake News Detection

VeriFact checks claims in **English, Hindi and Hinglish** messages the way a human
fact-checker does. It finds the factual claims, retrieves evidence from trusted
sources, and uses a fine-tuned transformer to decide whether the evidence
**supports** or **refutes** each claim, then shows that evidence as proof.

See [ROADMAP.md](ROADMAP.md) for known limitations and the development plan.

```
message ─► clean ─► language ID ─► claim extraction
                                        │  (per claim)
                                        ▼
            BM25 + dense (FAISS) retrieval ─► RRF fusion ─► cross-encoder re-rank
                                        │  top-k passages
                                        ▼
        NLI verifier (mDeBERTa):  [CLS] claim [SEP] evidence [SEP] ─► SUPPORTS / REFUTES / NEI
                                        │
                                        ▼
         rank-weighted aggregation ─► TRUE / FALSE / PARTLY VERIFIED / UNVERIFIED
                                       (+ style-classifier fallback when no evidence is found)
```

## Repository layout

```
src/verifact/
  data/          dataset loaders: FEVER (HF Hub), X-Fact, tables (IndicClaimBuster, IFND), MT
  preprocess/    cleaning, language ID (en / hi / hi-Latn), claim extraction
  baselines/     TF-IDF + logistic regression
  models/        transformer fine-tuning (NLI, style BERT, claim detector) + inference
  retrieval/     corpus chunking, BM25, dense FAISS, RRF hybrid, cross-encoder re-ranker
  pipeline/      end-to-end pipeline + verdict aggregation
  eval/          accuracy, macro-F1, Recall@k, MRR, FEVER-style score
scripts/         prepare_data, fetch_factchecks, translate_pairs, train, train_tfidf,
                 evaluate, build_index, verify
configs/         YAML configs for every model + the pipeline
app/             Streamlit demo
notebooks/       Colab quickstart (GPU training)
tests/           offline tests, including a real (tiny-model) training run
data/sample/     small sample corpus and NLI data for smoke tests
```

## Setup

```bash
pip install -r requirements.txt
python -m pytest -q          # runs offline on CPU
```

Training needs a GPU: use `notebooks/colab_quickstart.ipynb` on Google Colab or
Kaggle (free T4). Everything else (TF-IDF baselines, BM25, tests) runs on a laptop.

## Data

| Dataset | Use | How to get it |
|---|---|---|
| FEVER (gold evidence) | Stage-1 verifier training | `scripts/prepare_data.py fever` (Hugging Face Hub; run with `--inspect` first) |
| X-Fact | Multilingual train/test, OOD test | `git clone https://github.com/utahnlp/x-fact data/raw/x-fact` |
| IndicClaimBuster | Hindi / Bengali / code-mixed verification | Password-protected: request access through the Google form in [the repo](https://github.com/pritampal98/indic-claim-buster), then `prepare_data.py hindi --icb FILE --icb-claim-col ...` |
| Machine-translated FEVER | Balanced Hindi training data | `scripts/translate_pairs.py` (NLLB-200) |
| IFND | Style baseline (Indian news) | Hugging Face dataset `rathore11/IndianNews` |
| Fact-check articles | Retrieval corpus | `scripts/fetch_factchecks.py` (Google Fact Check Tools API, free key) |

**Important finding about X-Fact Hindi.** All 1,500+ Hindi X-Fact claims come from two
debunking sites (aajtak.in, hindi.newschecker.in), so **none are labelled true**.
A model trained on all languages learns the shortcut "Hindi → false" and scores a
meaningless 100% on the Hindi test. `evaluate.py` flags single-class test sets.
Balanced Hindi evaluation needs IndicClaimBuster or translated FEVER (with a
human-checked sample).

## Pipeline: commands in order

```bash
# 1. Data
python scripts/prepare_data.py fever --inspect
python scripts/prepare_data.py fever
git clone --depth 1 https://github.com/utahnlp/x-fact data/raw/x-fact

# 2. Baselines
python scripts/train_tfidf.py --mode pair   --train data/processed/fever/train.jsonl --out artifacts/tfidf_pair.joblib
python scripts/train_tfidf.py --mode single --train data/processed/fever/train.jsonl --out artifacts/tfidf_claim.joblib

# 3. Verifier, stage 1 (English FEVER, GPU)
python scripts/train.py --config configs/nli_fever.yaml

# 4. Hindi data + verifier, stage 2
python scripts/translate_pairs.py --input data/processed/fever/train.jsonl --n 6000 \
    --out data/processed/fever_hi/translated.jsonl
python scripts/prepare_data.py hindi --xfact-dir data/raw/x-fact --langs all \
    --translated data/processed/fever_hi/translated.jsonl \
    --mix-fever data/processed/fever/train.jsonl --mix-n 3000
python scripts/train.py --config configs/nli_hindi.yaml

# 5. Evaluate everything on every test set (the cross-dataset table)
python scripts/evaluate.py --model artifacts/nli_hindi/best --data \
    data/processed/hindi/test.jsonl data/processed/hindi/xfact_ood.jsonl \
    data/processed/hindi/translated_test.jsonl --out results/nli_hindi.json

# 6. Retrieval corpus + indexes, then run the system
python scripts/prepare_data.py corpus --docs data/raw/factchecks_hi.jsonl data/raw/factchecks_en.jsonl \
    --from-pairs data/processed/hindi/train.jsonl
python scripts/build_index.py --config configs/pipeline.yaml
python scripts/verify.py "सरकार 1 दिसंबर से सभी 500 के नोट बंद कर रही है"
streamlit run app/streamlit_app.py
```

Quick check without training anything: `--set verifier.model_dir=...` points the
pipeline at any trained model, and `retrieval.corpus=data/sample/...` at a corpus.

## Local experiment tracking

Install the optional MLflow dependency once. Run all commands from the repo
root. The file store needs no account or tracking server.

```bash
python -m pip install -r requirements-tracking.txt
```

Enable the file backend for the current shell. In PowerShell, run
`$env:MLFLOW_ALLOW_FILE_STORE = "true"`. In Bash, run
`export MLFLOW_ALLOW_FILE_STORE=true`.

```bash
python scripts/train.py --config configs/nli_fever.yaml --set tracking.enabled=true
python scripts/evaluate.py --model artifacts/nli_fever/best --data data/processed/fever/dev.jsonl --set tracking.enabled=true
python scripts/train_tfidf.py --mode pair --train data/processed/fever/train.jsonl --out artifacts/tfidf_pair.joblib --set tracking.enabled=true
mlflow ui --backend-store-uri ./mlruns
```

Open the local UI at `http://127.0.0.1:5000`. Set `tracking.enabled: true` in
`configs/experiments.yaml` to enable it by default, or override
`tracking.directory` and `tracking.experiment` there. Evaluation and TF-IDF
settings also accept YAML via `--config`. Explicit CLI flags take precedence.

Runs record the resolved configuration, Git commit and dirty state, package
versions, dataset file and effective-row hashes, accuracy, macro-F1, per-class
F1, and labeled confusion matrices. Transformer training records its loss
curve. TF-IDF records the fitted training log loss, since the solver exposes
no step history. Evaluation links to the tracked training run when the model
still matches its provenance record. Keep the `verifact_run.json` file with a
copied checkpoint, or the adjacent `*.verifact_run.json` with a copied TF-IDF
model. Keep the run’s metadata alongside published results.

```bash
python scripts/hash_data.py
python scripts/hash_data.py --verify
python scripts/hash_data.py --set manifest.root=artifacts manifest.output=artifacts/MANIFEST.json
```

The default manifest is `data/MANIFEST.json`. It contains relative file paths,
sizes, and SHA-256 digests. It excludes itself, nested Git metadata, and
`.env` files. Hashes cover the bytes on disk, including line endings.
Regenerate it after intentional data changes. When building new
training data, run the overlap check against evaluation splits and exclude
X-Fact Hindi from training.

## Full FEVER training matrix

The full matrix runs Stage 1, Hindi, and a matched English control for seeds
42, 13, and 2026. It audits held-out overlap, resumes from verified
checkpoints, and updates a partial results table after each seed.
See [the Kaggle and Colab cells](notebooks/full_training.md).

[Task 1.3 CPU pilot and Stage 3 evaluation](notebooks/factcheck_training.md) describes collection, review, and the matched FEVER control.

## Tune the retrieval relevance floor

The floor is disabled by default. The commands below use the re-ranker and
paths in `configs/pipeline.yaml`. First build FEVER-style pairs from
`data/processed/fever/dev.jsonl` and `data/processed/hindi/dev.jsonl`. Provide
the translated FEVER Hindi dev split at the latter path. You can set another
path with `--set relevance.fever_inputs.hi=PATH`. If you have romanized FEVER
dev pairs, pass `relevance.fever_inputs.hi-Latn=PATH` as another override.
Otherwise Hinglish scores come from the KB set.

```bash
python scripts/build_relevance_set.py fever
python scripts/build_relevance_set.py kb
```

The KB export retrieves up to five passages per claim from
`data/corpus/passages.jsonl`. Open `data/relevance/kb_pairs_to_label.csv` and
fill every `relevant` cell with `yes` or `no`. Any passage that helps settle
the claim is relevant, including evidence that refutes it. Keep the CSV in
UTF-8. The FEVER positives are balanced between SUPPORTS and REFUTES for each
available language. The retrieved FEVER negatives are heuristic, so review a
sample for accidentally relevant pairs before interpreting the scores.

Install the tracking dependency with `python -m pip install -r requirements-tracking.txt`.
In PowerShell, run `$env:MLFLOW_ALLOW_FILE_STORE = "true"`. Then run

```bash
python scripts/tune_relevance.py
python scripts/compare_relevance.py
```

The tuner writes `data/relevance/tuning.json` and an MLflow run with separate
FEVER, KB, and combined thresholds, evidence-type precision and recall, and
English, Hindi, and Hinglish score distributions. Each evidence-type precision
uses the irrelevant pairs as its comparison group. The proposed threshold comes
from the KB pairs, which match the deployed passage format. The comparison runs
all eight claims twice against the same corpus and checkpoint and writes
`data/relevance/demo_comparison.json`. It reports which verdicts changed and
flags any correct verdict that became incorrect. The eight claims also appear
in the KB annotation set, so treat the comparison as a regression check.
If it reports zero regressions, you can copy `proposed_threshold` to
`retrieval.min_rerank_score` and pin `retrieval.reranker_revision` to the
recorded revision. Otherwise leave the floor `null` and inspect the lost
evidence. To test a different value, run
`python scripts/compare_relevance.py --set relevance.threshold=VALUE`.

## Experiments for the report

| # | Experiment | What it shows |
|---|---|---|
| 1 | TF-IDF claim-only vs TF-IDF claim+evidence vs BERT style vs NLI verifier | What evidence and deep learning each add |
| 2 | Train on FEVER → test on X-Fact / IndicClaimBuster | Cross-dataset generalization |
| 3 | English-only verifier vs + translated Hindi vs + IndicClaimBuster | Cross-lingual transfer |
| 4 | BM25 vs dense vs hybrid vs hybrid + re-ranker (Recall@5, MRR) | The retrieval ablation |
| 5 | Native multilingual vs translate-to-English | Pipeline design choice |
| 6 | Paraphrased claims | Robustness |

### Results so far (TF-IDF + LR, X-Fact, 13 languages)

| Model | X-Fact test (n=2773) acc / macro-F1 | X-Fact OOD (n=1436) acc / macro-F1 |
|---|---|---|
| TF-IDF claim only | 0.734 / 0.729 | 0.768 / 0.695 |
| TF-IDF claim + evidence | 0.752 / 0.748 | 0.787 / 0.712 |

Evidence adds only about 2 points with bag-of-words features. Showing that the NLI
verifier makes much better use of evidence is the core claim of the project.

## Practical tips

- **T4 time budget:** mDeBERTa-base, 256 tokens, 60k examples ≈ 1.5–2 h per epoch.
  Use `--set data.max_train=20000` for a first run.
- If mDeBERTa's loss becomes `nan` with fp16, set `train.fp16=false` or switch to XLM-R.
- Save `artifacts/` to Google Drive: Colab deletes local files when the session ends.
- Fix seeds and report mean ± std over 3 seeds for your main results.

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

FEVER (Thorne et al., 2018), X-Fact (Gupta & Srikumar, 2021), IndicClaimBuster
(Pal et al., 2025), IFND (Sharma & Garg, 2021), MultiClaim (Pikuliak et al., 2023).
Pretrained models: mDeBERTa-v3, MuRIL, multilingual-E5, mMiniLM cross-encoder, NLLB-200.
