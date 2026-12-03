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

1. Upload `data/processed/factchecks/full/article_candidates.jsonl` as a
   **private** Kaggle dataset. It contains publisher text.
2. In a GPU notebook, check out this branch with the Task 1.2 checkout cell,
   with `REF = "feature/factcheck-data"`. Install `requirements.txt`, then run:

   ```python
   run(sys.executable, "scripts/score_factcheck_candidates.py",
       "--candidates", "/kaggle/input/YOUR-CANDIDATES/article_candidates.jsonl",
       "--cache", "/kaggle/working/independent_nli_scores.sqlite",
       "--set", "independent_nli.device=cuda", "independent_nli.batch_size=64")
   ```

   The same pinned model revision runs in FP32. The cache key holds the model,
   revision and precision, not the device, so GPU scores are reused locally.
3. Download `independent_nli_scores.sqlite`, merge it, and finish locally:

   ```powershell
   .\.venv\Scripts\python.exe scripts\score_factcheck_candidates.py --merge Downloads\independent_nli_scores.sqlite --cache data/processed/factchecks/full/independent_nli_scores.sqlite
   .\.venv\Scripts\python.exe scripts\fetch_factchecks.py --full --out data/processed/factchecks/full
   ```

   The local run finds the scores cached. The Kaggle script does not apply
   the FEVER/X-Fact blocklist, so it scores a superset of corrections. The
   few pairs it lacks are scored on the CPU.

## Kaggle after pilot approval

1. Attach the private inputs for the approved full collection, including
   report.json and the four split JSONLs, the exact collection YAML and the
   same FEVER, Hindi, and X-Fact files used in the overlap audit. Keep inputs
   in private storage. Attach the best Hindi checkpoint from each Task 1.2
   seed (42, 13, 2026). Preserve the config, tokenizer and provenance sidecar
   with each model.
2. Use the checkout and dependency cells from the
   [Task 1.2 notebook guide](full_training.md). Point the Stage 3
   collection_config at a YAML with paths accessible from Kaggle. Stage 3
   rejects pilot inputs and changed data hashes.
3. Preflight and run seed 42 with the same settings. Remove through-seed
   to run all seeds in order. Use a dedicated private backup dataset and
   restore_from on subsequent notebooks, following the Task 1.2 guide.

```bash
python scripts/run_factcheck_matrix.py --preflight --through-seed 42 --set \
  matrix.collection_config=/kaggle/working/factcheck_paths.yaml \
  matrix.collection_dir=/kaggle/input/FACTCHECK_DATA/full \
  'matrix.checkpoint_template=/kaggle/input/TASK_12_MODELS/full/seed-{seed}/hindi/best' \
  matrix.root=/kaggle/working/verifact-factcheck \
  matrix.scratch=/kaggle/temp/verifact-factcheck
```

Use the same command without preflight for the GPU run. The saved Stage 3
report includes paired differences across seeds. The masked and shuffled
variants hold the examples, gold labels, and decision mode fixed. Report
coverage alongside score drops, especially for sparse Hinglish and for
X-Fact Hindi, where only REFUTES recall is interpretable. Masking can also
remove legitimate semantic cues, so inspect large drops together with the
shuffle results and sample passages.
