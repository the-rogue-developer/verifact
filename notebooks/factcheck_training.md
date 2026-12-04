# Task 1.3 real fact-check data

## Windows CPU NLI replay

The replay uses the ordered review manifest if present. Older pilots saved
their retained split rows, so the report records how many original reviews
could be recovered. Candidate extraction and NLI inference are cached under
the ignored output directory. A second run with the same extraction settings
can reuse both caches.

```powershell
Set-Location C:\Users\Ritikesh\Documents\Projects\verifact
.\.venv\Scripts\python.exe -m pip install -r requirements-factcheck.txt
.\.venv\Scripts\python.exe scripts\fetch_factchecks.py --replay-pilot data/processed/factchecks/pilot-contrastive --out data/processed/factchecks/pilot-nli-v2 --set articles.delay_seconds=0.75
if ($LASTEXITCODE -ne 0) { throw "The fact-check NLI replay failed" }
Get-Content data\processed\factchecks\pilot-nli-v2\report.json -Raw -Encoding utf8
Get-Content data\processed\factchecks\pilot-nli-v2\refutes_examples.jsonl -Encoding utf8
Get-Content data\processed\factchecks\pilot-nli-v2\supports_examples.jsonl -Encoding utf8
```

The first scoring run downloads the pinned independent NLI model into the
Hugging Face cache. The pilot uses CPU FP32. Add ```--prepare-candidates```
before ```--set``` to fetch article windows in advance. A fresh discovery
pilot uses ```--pilot``` with ```FACTCHECK_API_KEY``` in the environment.

## Evidence and shortcut audit

The collector keeps short sentence windows from the article’s own conclusion,
findings and body. The pinned [independent multilingual NLI model](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)
scores each passage as the premise and the claim as the hypothesis. A
contrastive pair needs contradiction for the original claim and entailment
for the correction on exactly the same passage. Refutations with adequate
contradiction can stand alone. Text that closely copies the claim at passage
or sentence level is excluded, both during screening and as a final check on
every output pair. Thresholds and the window budget are configured in the
collection YAML.

A correction must be a standalone factual statement. Headline verdict tails
("…, viral claim false") are stripped; verdicts, reports of the fact-checker's
own search ("we found", "a keyword search did not yield"), context-dependent
openings ("he", "उस दौरान"), dangling fragments and "X falsely shared as Y"
headlines are rejected. An entailed correction must also find at least half of
its content words in the passage, because the NLI model sometimes entails
hypotheses that add names or dates the passage never mentions. The report
gives the rejection counts and the mean claim–evidence word overlap by label,
which shows whether overlap alone could separate SUPPORTS from REFUTES.

Review-level outcomes and scores are written to ```nli_audit.jsonl```. The
sample exports include the scores for the displayed evidence. Review the
screened corrections for full entailment.

The training audit compares the best score-ordered correction, the
non-negation preference, and the final sample after downsampling negated
SUPPORTS. Downsampling runs before label balancing, so balancing sees the
final SUPPORTS count. The report also gives claim-only TF-IDF accuracy and the
evaluation-split majority rate for the chronological test and Factly holdout.
The vectorizer and classifier fit the training claims only. Dates target
70/10/20 by original chronological review count, with Factly isolated.

The pilot uses the disclosed reuse policies for
[Alt News](https://www.altnews.in/about/),
[Factly](https://fcnapp.mcaindia.in/application/applicationfactly-media-research8527),
[Newschecker](https://newschecker.in/more-information),
[Vishvas News](https://www.vishvasnews.com/ethics-compliance-framework/),
[NewsMeter](https://fcnapp.mcaindia.in/application/applicationnewsmeter6b51),
and [PIB](https://www.pib.gov.in/content/3604_2_CopyrightPolicy.aspx).
Vishvas News and NewsMeter are enabled for this non-commercial academic project.
PIB is limited to its own press-release pages. The crawler checks robots.txt
at runtime, including redirects. BOOM's no-edit republication policy and India
Today's dataset restrictions leave those profiles disabled unless suitable
permission is obtained. [BOOM policy](https://www.boomlive.in/republishing-guidelines)
· [India Today policy](https://www.indiatoday.in/correction-policy)

Stop after the pilot review. Keep its outputs under the ignored data tree.

## Threshold comparison and scale estimate

Replays that share the article and score caches cost seconds, so the
contradiction threshold can be compared by copying `article_candidates*` and
`independent_nli_scores.sqlite` into a new output directory and replaying with
`--set independent_nli.contradiction_threshold=0.7`.

The count pass reads ClaimReview metadata only (no articles) for every enabled
publisher and language, then projects split sizes by multiplying each
publisher's available reviews by its pilot survival rate:

```powershell
.\.venv\Scripts\python.exe scripts\count_factchecks.py --out data/processed/factchecks/api-counts/counts.json
.\.venv\Scripts\python.exe scripts\count_factchecks.py --reuse-counts data/processed/factchecks/api-counts/counts.json --pilot-report data/processed/factchecks/pilot-nli-v2/report.json --out data/processed/factchecks/pilot-nli-v2/scale_estimate.json
```

The projection is reported with and without the pilot-only publishers
(Vishvas News, NewsMeter). The full collection now includes all four
publishers, with NewsMeter as the unseen-publisher test.

## Full collection

Settings: contradiction 0.7, entailment 0.9, NewsMeter held out, dev/test
cut-offs at the 70th and 80th review-date percentiles of the collected
non-holdout reviews.

### Step 1: discover and download (laptop, resumable)

```powershell
.\.venv\Scripts\python.exe scripts\fetch_factchecks.py --full --prepare-candidates --out data/processed/factchecks/full
```

The first run pages through every review of the four publishers in English
and Hindi (metadata only) and saves `review_manifest.jsonl`. It then
downloads one article at a time per site, never faster than one request per
second, and slower when robots.txt sets a Crawl-delay. Every finished article
is appended to `article_progress.jsonl`. Press Ctrl+C at any time. Running the
same command again resumes from the saved manifest without new API queries
and skips finished articles. Network errors, HTTP 429 and 5xx are retried
after 30 s and 120 s. They are never saved as drops. A site that fails 20
times in a row is paused. The run then ends with "rerun to resume". When every
article has an outcome, the command writes `article_candidates.jsonl`.

### Step 2a: NLI scoring on the laptop CPU

```powershell
.\.venv\Scripts\python.exe scripts\fetch_factchecks.py --full --out data/processed/factchecks/full
```

Scores are committed to `independent_nli_scores.sqlite` after every batch, so
an interrupted run continues where it stopped.

### Step 2b: NLI scoring on a Kaggle T4

The candidate file holds publisher text, so the Kaggle dataset must stay
**private**. Its folder is `data/processed/factchecks/full/kaggle-candidates/`
with `article_candidates.jsonl` and `dataset-metadata.json`. Create it once
with `kaggle datasets create -p <folder>`, which is private unless `--public`
is passed.

Notebook settings: GPU T4 (the cell below exposes one device), Internet on
for the GitHub checkout and the Hugging Face model download. Attach the
private candidates dataset. No secrets are needed, because the scores are
downloaded from the notebook output.

#### F1. Paths and pinned commit

```python
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one T4; set before torch initialises CUDA
from pathlib import Path

REPO = Path("/kaggle/working/verifact")
REF = "4e026912c1877d0554f19e5903f103dae41576f0"  # pinned scoring code
CANDIDATES = Path("/kaggle/input/verifact-factcheck-candidates/article_candidates.jsonl")
CACHE = Path("/kaggle/working/independent_nli_scores.sqlite")
LOG = Path("/kaggle/working/scoring.log")
```

#### F2. Checkout, minimal dependencies, GPU check

```python
import subprocess, sys

def run(*args, cwd=None):
    subprocess.run([str(arg) for arg in args], cwd=cwd, check=True)

if not REPO.exists():
    run("git", "clone", "https://github.com/the-rogue-developer/verifact.git", REPO)
run("git", "fetch", "origin", REF, cwd=REPO)
run("git", "checkout", "--detach", "FETCH_HEAD", cwd=REPO)
os.chdir(REPO)
run("git", "rev-parse", "HEAD")
# Kaggle already provides torch, transformers and pandas; do not reinstall torch.
run(sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-factcheck.txt", "sentencepiece", "protobuf")

import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 1, "Select one T4 GPU"
print(torch.cuda.get_device_name(0), "| torch", torch.__version__)
assert CANDIDATES.is_file(), f"Attach the private candidates dataset: {CANDIDATES}"
```

#### F3. Score

```python
cmd = [sys.executable, "scripts/score_factcheck_candidates.py", "--candidates", str(CANDIDATES),
       "--cache", str(CACHE), "--set", "independent_nli.device=cuda", "independent_nli.batch_size=64"]
with open(LOG, "a", encoding="utf-8") as log, subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as proc:
    for line in proc.stdout:
        if "Loading weights" not in line:
            print(line, end="", flush=True)
        log.write(line)
assert proc.returncode == 0, f"scoring failed, see {LOG}"
```

The line marked `speed check after the first 1,000 pairs` gives the pace;
pairs are sorted by length, so the overall rate ends a little lower. If the
session stops, rerun F2 and F3: finished batches are already in the SQLite
cache in `/kaggle/working`.

#### F4. Check and download

```python
import sqlite3
with sqlite3.connect(CACHE) as db:
    print(db.execute("SELECT COUNT(*) FROM scores").fetchone()[0], "scores in", CACHE)
```

Download `independent_nli_scores.sqlite` (and `scoring.log`) from the
notebook's Output panel. Then finish locally:

```powershell
.\.venv\Scripts\python.exe scripts\score_factcheck_candidates.py --merge $HOME\Downloads\independent_nli_scores.sqlite --cache data/processed/factchecks/full/independent_nli_scores.sqlite
.\.venv\Scripts\python.exe scripts\fetch_factchecks.py --full --out data/processed/factchecks/full
```

The same pinned model revision runs in FP32. The cache key holds the model,
revision and precision, not the device, so the GPU scores are reused locally.
The Kaggle script does not apply the FEVER/X-Fact blocklist, so it scores a
superset of corrections. Any pair it lacks is scored on the laptop CPU.

### Step 3: overlap-matched train split

`balance.overlap_bins: 10` replaces random 60/40 REFUTES downsampling in
train. Train rows are grouped into (publisher, language, overlap decile)
cells. Overlap is the share of the claim's content words found in the
evidence. In each cell with S SUPPORTS and R REFUTES, the build keeps
m = min(S, R / 1.5) SUPPORTS and 1.5·m REFUTES. Every cell then holds 60/40,
so both labels have the same overlap distribution. No other choice keeps more
rows while matching exactly. Matching and the negation cap alternate until
the gap is at most 10 points, and the last step is always a match.

Why it is needed: derived SUPPORTS must pass the grounding rule (at most 50%
of their content words missing from the evidence). So no SUPPORTS has
overlap below 0.5, while REFUTES are spread over the whole range. Without
matching, "high overlap means SUPPORTS" would be a free shortcut. The cost is
that train has no REFUTES below 0.5 overlap. The overlap-stratified Stage 3
metrics show whether that hurts on low-overlap test claims.

`report.json` records the bin edges, the per-label bin shares before and
after (`train_overlap_matching`) and the claim-only and overlap-only
baselines before and after (`before_overlap_matching`). The overlap-only
baseline is logistic regression on three numbers per pair: claim coverage,
content-word Jaccard and copy similarity.

### Step 4: human spot check of derived SUPPORTS

```powershell
.\.venv\Scripts\python.exe scripts\supports_spotcheck.py export --collection data/processed/factchecks/full
# fill "grounded" with yes/no in supports_spotcheck.csv, then:
.\.venv\Scripts\python.exe scripts\supports_spotcheck.py score --collection data/processed/factchecks/full
```

The export is 40 English and 20 Hindi random derived SUPPORTS from train.
Scoring gives the grounded rate with a 95% Wilson interval. The Wilson
interval stays sensible for n = 60 and rates near 1, where the normal
approximation does not. Scoring also tests two stricter rules: entailment
≥ 0.95, and that every number and capitalised name in the correction appears
in the evidence. For each rule it reports how many derived SUPPORTS it would
remove per split, and how many of the reviewed "no" and "yes" rows it would
catch.

## Stage 3 evaluation plan

The headline numbers come first in `RESULTS.md`:
- X-Fact 2-way macro-F1
- X-Fact Hindi REFUTES recall (that slice is all REFUTES, so only recall is
  meaningful)

Every two-way set also reports:
- **Overlap buckets:** low (< 0.5), mid (0.5–0.8) and high (≥ 0.8)
  claim–evidence overlap, with accuracy and per-label recall. Macro-F1 is
  not used here, because the low fact-check bucket holds only REFUTES.
- **Gain over the text-only baselines:** the claim-only and overlap-only
  baselines are trained on the same fact-check train split, and the report
  shows their majority rate, accuracy and macro-F1.
- **Verdict-word masking and evidence shuffling:** these were already part
  of the Stage 3 evaluation.

### Is the X-Fact gain real?

Claims alone separate fact-check labels well (claim-only macro-F1 0.778 on
test_time): headline-style corrections look different from rumour-style
claims. A model can therefore raise X-Fact Hindi REFUTES recall by
predicting REFUTES for anything that looks like a rumour.

The claim-only baseline trained on our train split shows this before any
training: on X-Fact Hindi it reaches REFUTES recall 0.745 without seeing
evidence (Task 1.2 Hindi: 0.027). On X-Fact test it predicts REFUTES for
80% of rows (gold 58.5%), with SUPPORTS recall 0.169. These numbers are in
`full/xfact_text_only_baselines.json`.

For X-Fact test, OOD and Hindi, `RESULTS.md` therefore shows these columns
for both baselines and all three models:
- SUPPORTS recall and REFUTES recall
- predicted vs gold REFUTES rate
- real vs shuffled-evidence score

The check compares Stage 3 with Task 1.2 Hindi, paired by seed, with
thresholds in `matrix.gain_check`. A gain is real only if all three hold:
1. REFUTES recall goes up.
2. SUPPORTS recall falls by at most 0.05.
3. Macro-F1 with shuffled evidence is at least 0.05 below macro-F1 with the
   real evidence.

X-Fact Hindi has no SUPPORTS, and its shuffled evidence is still debunking
text. So its gain counts as real only if X-Fact test passes all three
checks. A context row shows Stage 3 REFUTES recall minus the claim-only
baseline's.

## Stage 3 on Kaggle

Notebook: [`kaggle_factcheck_stage3.ipynb`](kaggle_factcheck_stage3.ipynb).
It is pinned to `820954bb8cd90e22431337127afb320c8bc582aa`.

**Inputs (private datasets):**
- `ritikeshkunwar/verifact-factcheck-stage3-inputs`: the four splits,
  `report.json` and byte-identical copies of the ten overlap-audit reference
  files (FEVER, Hindi, X-Fact). Stage 3 re-hashes all of them against
  `report.json`.
- `ritikeshkunwar/verifact-rolling-state`: the Task 1.2 state. Each seed
  starts from `full/seed-{seed}/hindi/best`.

**Backups:** the rolling state goes to the private
`ritikeshkunwar/verifact-factcheck-stage3-state`, which was created empty.

**Settings:** GPU T4 (the notebook hides the second GPU and asserts that one
device is visible), Internet on, notebook secret `KAGGLE_API_TOKEN`.

**Estimate for all three seeds in one session, T4 (about 1.5–2.5 h):**
- **Training, 20–35 min:** six arms of 3,965 rows × 2 epochs (≈ 496 steps
  each). Scaled from the Task 1.2 continuation pace, with a margin for the
  longer fact-check passages.
- **Evaluation, 35–55 min:** nine models (three per seed) × about 41,300
  pairs. That is FEVER dev 10,000, plus Hindi test 399, plus three variants
  of 10,302 two-way pairs. At the logged 112–185 pairs/s this is about
  4–6 min per model.
- **Backups, 15–40 min:** about 15 uploads of a 1–6 GB archive, one per
  checkpoint (step 250), per finished arm and per finished seed. The upload
  speed was not measured for Task 1.2, so time the first upload and adjust.
- **Setup, about 10 min:** dependencies, preflight, and loading the inputs.

The matrix writes its report to `STATE/stage3/RESULTS.md`. It contains:
- the primary X-Fact metrics;
- the "is the X-Fact gain real?" check;
- the gains over the text-only baselines;
- every metric with masked and shuffled variants and overlap buckets.

**Measured (2026-12-04 run):** 216 min from the first training run to the
last evaluation, plus setup. The estimate above was too low:
- **Training arms took 12–17 min each.** Compute was only about 3–4 min
  (≈ 2.8 steps/s); the rest was the two checkpoint uploads and the final
  backup, 2.5–7 min each.
- **Each model evaluation took 13.0 min,** about 53 pairs/s including
  loading.
- Seed-level backups between runs added about 13 min in total.

## Stage 3b: rehearsal mix (all three labels)

Stage 3 trained on 2 labels only and the models forgot NOT ENOUGH INFO
(FEVER dev NEI recall 0.857 → 0.389, Hindi test 0.761 → 0.171). Stage 3b uses
the same seeds, start checkpoints and evaluation with a rehearsal mix.

### Step 1: build the mix locally

```
python scripts/build_rehearsal_mix.py --config configs/nli_factcheck_rehearsal.yaml
```

It writes `data/processed/factchecks/stage3b/`:
- **Training arms:**
  - `train_factcheck.jsonl`: fact-check train 3,965, label-balanced FEVER
    3,336, 800 extra FEVER NEI rows and 1,429 Hindi-claim stage-2 rows,
    9,530 rows in all, 25% NEI;
  - `train_control.jsonl`: the same FEVER and Hindi rows, with the
    fact-check share replaced by unused FEVER rows with the same labels.
- **Combined dev** (`dev.jsonl`): fact-check dev + Hindi dev + 1,000
  held-out FEVER train rows. FEVER dev stays an untouched test.
- **NEI fact-check pairs for test_time only** (`nei_test_time.jsonl`, 500):
  - **How they are built:** a test_time claim with a passage from a
    different test_time article in the same language. Half are random
    (overlap < 0.2), half are BM25 neighbours at ranks 5–20, and the
    independent NLI model must call each pair neutral ≥ 0.9.
  - **Leak audit:** each claim and passage stays inside its split, and no
    passage occurs in another split.
  - **Why not in training:** pairs like these were planned for train and dev
    too, but were dropped on 2026-12-04. An overlap-only model found 91–95%
    of them (see RESULTS.md), so they would teach "low overlap → NEI". The
    matrix reports them in `test_time_3way` with that caveat.
- **`report.json`:** file hashes, the audit, the mix, overlap per label (mean
  and deciles) and a 3-way overlap-only baseline.

The build reuses the NLI score cache, so a rebuild needs no new scoring.

### Step 2: Kaggle

Notebook: [`kaggle_factcheck_stage3b.ipynb`](kaggle_factcheck_stage3b.ipynb),
pinned to `3a2b1ebfe4e00470c2acfb6bcf6230c160c376e6`.
Inputs: `verifact-factcheck-stage3-inputs`, `verifact-factcheck-stage3b-inputs`
(the build folder: the two arms, `dev.jsonl`, `nei_test_time.jsonl`, `report.json`) and `verifact-rolling-state`. Backups go to the private
`verifact-factcheck-stage3b-state`. Settings as in Stage 3.

The matrix rechecks every rehearsal file against `report.json`, reruns the
leak and claim-overlap audits, and adds `test_time_3way` (test_time plus its
NEI pairs, decided three-way) to the evaluation. The checkpointed matrix
keeps the final model; the dev set is a monitor, not a selector.

**Success criteria** (mean over seeds, fixed before the run):
1. FEVER dev and Hindi test macro-F1 ≥ Task 1.2 − 0.02 (paired by seed).
2. FEVER dev NEI recall ≥ 0.80.
3. Hindi test NEI recall ≥ 0.70: soft, reported with a 95% Wilson interval
   (n = 142).
4. test_time and NewsMeter macro-F1 ≥ 0.90.
5. Stage 3b beats its control on test_time and NewsMeter.

X-Fact is still reported but not judged: shuffled evidence improved every
Stage 3 model, so it does not measure evidence use.
