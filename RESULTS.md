# VeriFact results log

One row per (model, test set) evaluation. Add new rows at the bottom.
Accuracy and macro-F1 come from `scripts/evaluate.py` (raw JSON in `results/`
or in the Drive `results/` folder for Colab runs).

Never log single-class test sets (e.g. X-Fact Hindi, all false/misleading) as
real results: `evaluate.py` flags them, and 1.0 there only means "always says false".
They are only mentioned in the notes as a bias check (recall of REFUTES).

"two-way" = `evaluate.py --two-way`: NOT ENOUGH INFO is ignored and the model
picks SUPPORTS vs REFUTES (for test sets with no NEI labels, like X-Fact).

| Date | Model | Train data | Test set | n | Accuracy | Macro-F1 | Notes |
|---|---|---|---|---|---|---|---|
| 2026-11-25 | TF-IDF + LR, claim-only (`--mode single`) | X-Fact train, 13 languages | X-Fact test (13 languages) | 2773 | 0.734 | 0.729 | Style/claim-wording baseline, no evidence. `results/tfidf_claim_xfact.json` |
| 2026-11-25 | TF-IDF + LR, claim+evidence (`--mode pair`) | X-Fact train, 13 languages | X-Fact test (13 languages) | 2773 | 0.752 | 0.748 | Evidence adds only +1.8 acc / +1.9 F1. `results/tfidf_pair_xfact.json` |
| 2026-11-25 | TF-IDF + LR, claim-only (`--mode single`) | FEVER train, 60k | FEVER dev | 10000 | 0.576 | 0.578 | Well above chance (0.33) without evidence: FEVER claims carry label cues |
| 2026-11-25 | TF-IDF + LR, claim+evidence (`--mode pair`) | FEVER train, 60k | FEVER dev | 10000 | 0.582 | 0.573 | Evidence barely helps: bag-of-words can't model how claim and evidence relate |
| 2026-11-25 | mDeBERTa-v3 verifier | FEVER train, 20k, 1 epoch (6.5 min, T4) | FEVER dev | 10000 | 0.836 | 0.837 | +25 points over TF-IDF |
| 2026-11-25 | TF-IDF + LR, both modes | FEVER train, 60k | X-Fact test / OOD / Hindi | 2773 / 1436 / 149 | 0.01–0.17 | – | Fails completely: English word and character features don't transfer to other languages |
| 2026-11-25 | mDeBERTa-v3 verifier, 3-way | FEVER train, 20k, 1 epoch | X-Fact test (13 languages) | 2773 | 0.358 | 0.287 | Zero-shot cross-dataset. NEI predictions are always wrong here (no NEI gold) |
| 2026-11-25 | mDeBERTa-v3 verifier, 3-way | FEVER train, 20k, 1 epoch | X-Fact OOD | 1436 | 0.226 | 0.198 | Hindi bias check: REFUTES recall 0.0 on X-Fact Hindi (n=149, all false) |
| 2026-11-25 | mDeBERTa-v3 verifier, two-way | FEVER train, 20k, 1 epoch | X-Fact test (13 languages) | 2773 | 0.421 | 0.341 | Predicted SUPPORTS for 2586/2773 (93%); see Analysis |
| 2026-11-25 | mDeBERTa-v3 verifier, two-way | FEVER train, 20k, 1 epoch | X-Fact OOD | 1436 | 0.256 | 0.226 | Hindi bias check: REFUTES recall 0.027 on X-Fact Hindi |

## Run provenance

The dated rows above predate local experiment tracking. The notebook logs and
the tracked TF-IDF results JSON provide partial records. Exact data SHA-256
hashes and checkpoint lineage were not recorded for these rows. Recover the
original inputs and verify their provenance before adding run IDs to the
historical rows.

For a new tracked result, record the MLflow evaluation run ID and the training
run ID from `provenance.json`. Keep the resolved `config.json`, commit, data
hashes, and metrics with the run record. The repository can store the small
metadata files referenced by the results log.

## Full-scale multi-seed training (Task 1.2)

**Completed 2026-12-02, seeds 42, 13 and 2026.** Kaggle, one T4
(`CUDA_VISIBLE_DEVICES=0`), commit `62285f7`. Base model
`microsoft/mdeberta-v3-base` at `a0484667b22365f84929a935b5e50a51f71f159d`.
FEVER at `a6b8d891d393e97a4efac791afffb2d7de5e57c6`, X-Fact at
`c58b1ea78753977528485469428ff356a4b837e4`. Hindi splits: train 5,401 rows
(3,401 machine-translated plus 2,000 English rehearsal rows), dev 197, translated test 399.

Setup:
- **Stage 1:** all eligible FEVER train rows (226,967) for 2 epochs.
- **Two continuations from the same Stage 1 checkpoint**, each 2 epochs on 5,401 rows:
  - **Hindi:** the Hindi train split.
  - **English control:** the English originals of the 3,401 translated rows, plus the same 2,000 rehearsal rows.
  - Because the two arms share their size, labels and schedule, the paired difference isolates the effect of the Hindi text.
- **Preflight:** removed 1,310 FEVER rows whose claims match a held-out claim.
  - 933 of them are the English originals of Hindi test claims.
- **Run time:**
  - Seed 42: 4.3 h.
  - Seeds 13 and 2026: 6.7 h together.
- Full report and audit: `results/training_matrix_full/`.

Values are mean ± sample standard deviation over the 3 seeds. Δ is Hindi
minus English control, computed per seed, then averaged.

| Evaluation (macro-F1 unless noted) | n | Stage 1 | Hindi | English control | Paired Δ (Hindi − control) |
|---|---:|---:|---:|---:|---:|
| FEVER dev, 3-way | 10000 | 0.903 ± 0.001 | 0.898 ± 0.001 | 0.899 ± 0.002 | −0.002 ± 0.002 |
| Hindi translated test, 3-way | 399 | 0.772 ± 0.017 | **0.826 ± 0.004** | 0.768 ± 0.015 | **+0.058 ± 0.012** |
| Hindi translated test, 3-way, accuracy | 399 | 0.774 ± 0.018 | 0.829 ± 0.004 | 0.771 ± 0.014 | +0.058 ± 0.011 |
| X-Fact test, 3-way | 2773 | 0.289 ± 0.003 | 0.326 ± 0.013 | 0.295 ± 0.003 | +0.031 ± 0.013 |
| X-Fact test, 2-way | 2773 | 0.325 ± 0.014 | 0.358 ± 0.002 | 0.323 ± 0.009 | +0.035 ± 0.009 |
| X-Fact OOD, 3-way | 1436 | 0.202 ± 0.006 | 0.232 ± 0.004 | 0.205 ± 0.008 | +0.027 ± 0.010 |
| X-Fact OOD, 2-way | 1436 | 0.214 ± 0.011 | 0.245 ± 0.004 | 0.216 ± 0.009 | +0.029 ± 0.012 |
| X-Fact Hindi, REFUTES recall, 2-way (bias check) | 149 | 0.011 ± 0.004 | 0.027 ± 0.007 | 0.009 ± 0.004 | +0.018 ± 0.004 |

Paired Hindi − control difference on the Hindi test (macro-F1), by seed:
42: +0.067, 13: +0.064, 2026: +0.044.

**Findings**
1. **Hindi training helps Hindi, and the control rules out "just more training".**
   - The English control does not raise the Hindi score over Stage 1 (0.768 vs 0.772).
   - The Hindi arm adds +0.058 macro-F1 over the control, and the gain is positive for every seed.
   - It costs nothing measurable on FEVER dev (−0.002 ± 0.002).
   - The Hindi arm is also much more stable across seeds (std 0.004 vs 0.015–0.017).
2. **Full-data Stage 1 is much stronger in English, but not in Hindi zero-shot.**
   - FEVER dev macro-F1 rises from 0.837 (old 20K subset, 1 epoch) to 0.903.
   - Zero-shot Hindi stays at 0.772 ± 0.017, about the old **0.767**, and seed 42 alone scored 0.753.
   - The earlier Stage 1 runs did not exclude the English originals of the Hindi test claims; this run removed 933 of them from FEVER train.
   - So the old 0.767 may have been inflated by that overlap: a much stronger Stage 1, trained without it, scores no better on Hindi.
   - This is consistent with inflation but does not prove it. The overlap of the historical 20K subset was never measured, and the old run had a single seed.
3. **X-Fact performance is essentially unchanged.**
   - Stage 1 on X-Fact test, then (old run → new mean):
     - 3-way: 0.287 → 0.289 macro-F1.
     - 2-way: 0.341 → 0.325 macro-F1.
     - OOD 2-way: 0.226 → 0.214 macro-F1.
   - Ten times more FEVER data does not fix the cross-dataset failure described in the Analysis.
   - The Hindi continuation adds about +0.03 over the control on every X-Fact split, but all of them stay far below the in-domain TF-IDF reference (0.748).
   - REFUTES recall on the all-false X-Fact Hindi claims stays near zero (at most 5 of 149), so the "SUPPORTS by default" problem remains.
   - Real fact-check data (Task 1.3) is still the next step for X-Fact.

## Real fact-check training data (Task 1.3)

**Dataset built 2026-12-03.** Google Fact Check API reviews from Alt News,
Factly, Vishvas News and NewsMeter (28,761 reviews), with passages from the
fact-check articles.

Each pair was screened with an independent NLI model,
`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` at
`b5113eb38ab63efdd7f280f8c144ea8b13f978ce`:
- **REFUTES:** the passage contradicts the claim (contradiction ≥ 0.7).
- **SUPPORTS:** derived corrections from the same article that the same
  passage entails (entailment ≥ 0.9), plus true-rated reviews.

How the splits were made:
- **By date:** dev starts 2024-05-10 and test_time starts 2025-02-18.
- **Held-out publisher:** NewsMeter.
- **Train balancing:** 60/40 within (publisher, language, overlap decile)
  cells, so SUPPORTS and REFUTES have the same claim–evidence overlap
  distribution (mean 0.737 for both).
- **Negation gap:** 9.96 points.

| Split | Rows | REFUTES / SUPPORTS |
|---|---:|---:|
| train | 3,965 | 2,383 / 1,582 |
| dev | 1,605 | 1,156 / 449 |
| test_time | 3,175 | 2,315 / 860 |
| NewsMeter holdout | 2,769 | 2,273 / 496 |

Text-only baselines, trained on this train split, as macro-F1 (accuracy in
brackets):

| Baseline | test_time (majority 0.729) | NewsMeter (majority 0.821) | X-Fact test | X-Fact Hindi REFUTES recall |
|---|---:|---:|---:|---:|
| Claim-only TF-IDF | 0.778 (0.801) | 0.683 (0.762) | 0.441 | 0.745 |
| Overlap-only LR | 0.551 (0.730) | 0.500 (0.804) | 0.413 | 0.060 |

The claim-only baseline never sees evidence, yet it reaches 0.745 REFUTES
recall on X-Fact Hindi. It gets there by predicting REFUTES for 80% of
X-Fact test, where the gold rate is 58.5%. Stage 3 therefore reports the
"is the X-Fact gain real?" check (see `notebooks/factcheck_training.md`).

**SUPPORTS spot check (2026-12-04).** A human reviewer checked 60 random
derived SUPPORTS from train (40 English, 20 Hindi; seed 2026) against their
evidence.
- **Result:** 53 of 60 grounded, **88.3%** (95% Wilson CI 77.8–94.2%), above
  the 80% target.
- **Stricter rules tested, neither adopted:**
  - Entailment ≥ 0.95 would remove 15 grounded and 0 ungrounded rows.
  - Requiring every name and number to appear in the evidence would remove 2
    of the 7 ungrounded rows, but also 7 grounded rows and 275 train rows.
- **Decision:** the data is kept unchanged.

The 7 ungrounded rows, with the reviewer's notes:

| Correction (derived SUPPORTS claim) | NLI entailment | Reviewer note |
|---|---:|---|
| When searched on YouTube with the keywords ‘Motorcycle falls in pothole’, many search results were obtained. | 0.997 | nothing mentioned about many results |
| ऊँट के ऊपर हिंदी में कुछ लिखा देखा जा सकता है। | 0.996 | doesn’t mention that something is written in the haircut |
| तस्वीर में मौजूद महिला इन्फ़ोसिस फाउंडेशन की चेयरपर्सन सुधा मूर्ति हैं, न कि पारले जी गर्ल। | 0.979 | doesn’t mention about the picture, just mentions about sudha murthi |
| In the website, it is mentioned as a tour bus operated by City Sightseeing service operator in Bath city, England. | 0.971 | im not sure |
| तस्वीर में दिख रहे व्यक्ति पुरी के शंकराचार्य हैं। | 0.982 | partially correct |
| इस पोस्ट में इस्तेमाल की गई अखबार की कटिंग का शीर्षक और राहुल गांधी के नाम पर वायरल कटिंग का शीर्षक एक ही जैसा था। | 0.971 | (no note) |
| The images shared in the post are related to the 2018 fire accident in the Andhra Pradesh Superfast Express train. | 0.959 | (no note) |

Most failures are corrections that describe the fact-checker's own search,
or the picture, rather than the facts the passage states. All 7 received
high NLI entailment (0.96–1.00), which is why an entailment threshold
cannot remove them.

### Stage 3: continuing from the Task 1.2 Hindi models (2026-12-04)

**Setup.** Kaggle T4, code at `820954b`, seeds 42, 13 and 2026. Each seed
started from its own best Task 1.2 Hindi checkpoint and was trained in two
arms:
- **Stage 3:** the fact-check train split (3,965 rows, 2 labels).
- **FEVER control:** FEVER rows with the same count, label mix and steps.

Values are mean ± SD over seeds; differences are paired by seed. Raw report
and metrics: `results/factcheck_stage3/`.

**In-domain: a clear success.** The model uses the evidence here, not
verdict words or word overlap.

| Set | Claim-only | Task 1.2 Hindi | FEVER control | Stage 3 | Shuffled evidence | Verdict words masked |
|---|---:|---:|---:|---:|---:|---:|
| test_time macro-F1 | 0.778 | 0.636 | 0.683 | **0.947 ± 0.004** | 0.787 (−0.160) | 0.936 (−0.011) |
| NewsMeter holdout macro-F1 | 0.683 | 0.585 | 0.639 | **0.926 ± 0.006** | 0.781 (−0.145) | 0.893 (−0.033) |

**X-Fact: the gains fail the shuffle check.**

| Metric | Claim-only | Task 1.2 Hindi | FEVER control | Stage 3 |
|---|---:|---:|---:|---:|
| X-Fact test macro-F1 | 0.441 | 0.358 | 0.355 | 0.391 ± 0.031 |
| X-Fact OOD macro-F1 | 0.505 | 0.245 | 0.244 | 0.276 ± 0.028 |
| X-Fact Hindi REFUTES recall | 0.745 | 0.027 | 0.034 | 0.148 ± 0.040 |
| X-Fact test, predicted REFUTES rate (gold 0.585) | 0.799 | 0.079 | 0.073 | 0.095 |

Stage 3 beats the control on all three sets. REFUTES recall rises and
SUPPORTS recall does not fall. It fails the third check, though: shuffled
evidence should score clearly worse, and it scores *better*.

| Shuffled − real evidence | Task 1.2 Hindi | FEVER control | Stage 3 |
|---|---:|---:|---:|
| X-Fact test macro-F1 | +0.164 | +0.178 | +0.148 |
| X-Fact OOD macro-F1 | +0.277 | +0.276 | +0.246 |
| X-Fact Hindi REFUTES recall | +0.660 | +0.729 | +0.747 |

**Verdict:** under the pre-registered rule, the X-Fact gains are not shown
to be real.

Shuffled evidence improves *every* model, including the two that never saw
fact-check data. So this is a property of X-Fact's evidence, not of Stage 3:
- 92% of X-Fact test pairs share most of their content words with their
  snippet.
- With real snippets, all models lean towards SUPPORTS.
- An unrelated snippet pushes them towards REFUTES, the majority label.

Our interpretation: for these models, X-Fact's snippet evidence carries no
usable signal for the verdict. The claim-only baseline therefore dominates,
and X-Fact cannot measure evidence-based verification. As before, X-Fact
Hindi (all REFUTES) is not reported as an accuracy result.

**Regression: the models forgot NOT ENOUGH INFO.**

| Macro-F1 | Task 1.2 Hindi | FEVER control | Stage 3 | Δ Stage 3 vs Task 1.2 |
|---|---:|---:|---:|---:|
| FEVER dev | 0.898 | 0.747 | 0.723 ± 0.012 | −0.175 |
| Hindi test (n = 399) | 0.826 | 0.658 | 0.596 ± 0.030 | −0.231 |

The cause is NEI forgetting. Both arms train on 2 labels only, so the models
stop predicting NOT ENOUGH INFO. These figures come from the logged
confusion matrices (`results/factcheck_stage3/nei_recall.json`).

| NEI recall (precision) | Task 1.2 Hindi | FEVER control | Stage 3 |
|---|---:|---:|---:|
| FEVER dev (3,848 NEI) | 0.857 (0.912) | 0.421 (0.999) | 0.389 (0.995) |
| Hindi test (142 NEI) | 0.761 (0.853) | 0.272 (1.000) | 0.171 (1.000) |

The pattern is the same in every seed:
- SUPPORTS and REFUTES recall rise while their precision falls, because
  NEI claims are now labelled SUPPORTS or REFUTES, mostly REFUTES.
- The few NEI predictions that remain are almost always right.

Most of the loss also happens in the FEVER control, so the cause is the
2-label training, not the fact-check data. Stage 3 forgets somewhat more
than the control: −0.024 macro-F1 on FEVER dev and −0.063 on the Hindi test.

**Fixes after this run:**
- NEI precision and recall are now part of the Stage 3 evaluation.
- Dev macro-F1 is now scored over the labels present in dev. It had
  averaged in an always-zero NEI F1, which is why `training_metrics.json`
  shows ~0.63 dev macro-F1 for a model at ~0.95. No model choice depended
  on it: the checkpointed matrix keeps the final model, and dev is only
  reported.

### Stage 3b: rehearsal mix (run 2026-12-04)

Stage 3b repeats Stage 3 with a mix that keeps all three labels: same seeds,
start checkpoints and evaluation. The mix is fixed for all seeds; there are
9,530 rows per arm.

| Part | Stage 3b arm | Matched control |
|---|---:|---:|
| Fact-check train (2,383 R / 1,582 S) | 3,965 | replaced by FEVER rows with the same labels |
| FEVER train, label-balanced | 3,336 | same rows |
| Extra FEVER NEI rows | 800 | same rows |
| Hindi stage-2 rows (Hindi claims only) | 1,429 | same rows |
| **Labels (both arms)** | 3,160 S / 3,980 R / 2,390 NEI (25.1%) | identical |

The combined dev set (fact-check dev 1,605 + Hindi dev 199 + 1,000 held-out
FEVER train rows) is only monitored; FEVER dev stays an untouched test.

**Decision: no NEI fact-check pairs in training or dev.** The plan had
800 NEI fact-check pairs (a train claim with a passage from a different,
unrelated train article; half random, half BM25 ranks 5–20; independent NLI
neutral ≥ 0.9). The leak audit was clean, but the pairs carried a lexical
shortcut:

| Fact-check share | n | Mean overlap | 20th / 50th / 80th percentile |
|---|---:|---:|---|
| SUPPORTS | 1,582 | 0.737 | 0.57 / 0.73 / 0.91 |
| REFUTES | 2,383 | 0.737 | 0.57 / 0.73 / 0.90 |
| NEI pairs, random half | 400 | 0.016 | 0.00 / 0.00 / 0.00 |
| NEI pairs, BM25 half | 400 | 0.218 | 0.13 / 0.20 / 0.31 |

- **The shortcut:** a 3-way overlap-only baseline (logistic regression on
  overlap features) trained with these pairs found 95% of the NEI pairs in
  fact-check dev and 91% in test_time. The model would have learnt
  "low overlap → NEI", and low-overlap REFUTES would have drifted towards NEI.
- **What replaced them:** the pairs were dropped from training and dev, and
  800 extra FEVER NEI rows (mean overlap 0.548 for all FEVER NEI in the mix)
  took their place. NEI stays at 25%, and the control differs only in the
  fact-check share.
- **What remains:** 500 NEI pairs built the same way from test_time articles
  are still reported, as `test_time_3way`. Their NEI recall is not a
  meaningful test, since an overlap-only baseline reaches 0.91–0.95 on such
  pairs. NEI precision and the SUPPORTS/REFUTES recalls on that set are still
  informative.

The independent NLI model judged only ~34% of random unrelated passages as
neutral ≥ 0.9 (24% of BM25 neighbours). It often called unrelated pairs
contradictions. A likely cause is the verdict words in fact-check text, but
this has not been tested.

**Success criteria** (mean over seeds, fixed before the run):
1. FEVER dev and Hindi test macro-F1 ≥ Task 1.2 − 0.02 (paired by seed).
2. FEVER dev NEI recall ≥ 0.80.
3. Hindi test NEI recall ≥ 0.70: soft, with a 95% Wilson interval (n = 142).
4. test_time and NewsMeter macro-F1 ≥ 0.90.
5. Stage 3b beats its control on test_time and NewsMeter.

X-Fact is reported but not judged.

**Run.** Kaggle T4, notebook `notebooks/kaggle_factcheck_stage3b.ipynb` with
code at `3a2b1eb`, seeds 42, 13 and 2026. Private inputs:
`verifact-factcheck-stage3-inputs` v1, `verifact-factcheck-stage3b-inputs`
v1 (the mix files; their SHA-256s match `report.json`, which the notebook
re-checked before training) and `verifact-rolling-state` v61 (the Task 1.2
start checkpoints). Results and checkpoints: `verifact-factcheck-stage3b-state`
v21. Wall time 3 h 16 min (09:41–12:57 UTC): 6 training arms of 11–12 min
each and 9 evaluations of 12.5–12.9 min each. Raw report and metrics:
`results/factcheck_stage3b/`.

**Result: Stage 3b meets all five criteria** (mean ± SD over 3 seeds).

| Criterion | Task 1.2 Hindi | Stage 3b | Matched control | Result |
|---|---:|---:|---:|---|
| FEVER dev macro-F1 ≥ start − 0.02 (paired Δ +0.000 ± 0.002) | 0.898 ± 0.001 | 0.898 ± 0.001 | 0.894 ± 0.003 | PASS |
| Hindi test macro-F1 ≥ start − 0.02 (paired Δ −0.005 ± 0.007) | 0.826 ± 0.004 | 0.822 ± 0.010 | 0.838 ± 0.009 | PASS |
| FEVER dev NEI recall ≥ 0.80 | 0.857 ± 0.006 | 0.876 ± 0.005 | 0.818 ± 0.007 | PASS |
| Hindi test NEI recall ≥ 0.70 (soft; 95% Wilson CI 0.714–0.848) | 0.761 ± 0.000 | 0.791 ± 0.028 | 0.768 ± 0.007 | PASS |
| test_time macro-F1 ≥ 0.90, above control (paired Δ +0.318 ± 0.043) | 0.636 ± 0.012 | 0.943 ± 0.004 | 0.624 ± 0.047 | PASS |
| NewsMeter macro-F1 ≥ 0.90, above control (paired Δ +0.338 ± 0.026) | 0.585 ± 0.046 | 0.914 ± 0.002 | 0.576 ± 0.028 | PASS |

**NEI is back.** Stage 3 and Stage 3 control precision come from the logged
confusion matrices. Their near-1.0 precision only means they hardly ever
predicted NEI.

| NEI recall / precision | Task 1.2 Hindi | Stage 3 | Stage 3 control | Stage 3b | Stage 3b control |
|---|---:|---:|---:|---:|---:|
| FEVER dev recall | 0.857 ± 0.006 | 0.389 ± 0.024 | 0.421 ± 0.015 | **0.876 ± 0.005** | 0.818 ± 0.007 |
| FEVER dev precision | 0.912 ± 0.007 | 0.995 ± 0.003 | 0.999 ± 0.001 | 0.894 ± 0.004 | 0.939 ± 0.002 |
| Hindi test recall | 0.761 ± 0.000 | 0.171 ± 0.049 | 0.272 ± 0.053 | **0.791 ± 0.028** | 0.768 ± 0.007 |
| Hindi test precision | 0.853 ± 0.014 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.803 ± 0.016 | 0.865 ± 0.011 |

Stage 3b slightly exceeds the start model's NEI recall (+0.02 FEVER,
+0.03 Hindi) and pays 2–5 points of NEI precision for it.

**In-domain: the Stage 3 gain is kept.** The rehearsal mix costs −0.005 ± 0.006
(test_time) and −0.013 ± 0.006 (NewsMeter) against Stage 3, paired by seed.

| Macro-F1 | Claim-only | Stage 3 | Stage 3b | Stage 3b control | Stage 3b, shuffled evidence | Stage 3b, verdict words masked |
|---|---:|---:|---:|---:|---:|---:|
| test_time | 0.778 | 0.947 ± 0.004 | **0.943 ± 0.004** | 0.624 ± 0.047 | 0.780 (−0.162 ± 0.002) | 0.933 (−0.010 ± 0.001) |
| NewsMeter holdout | 0.683 | 0.926 ± 0.006 | **0.914 ± 0.002** | 0.576 ± 0.028 | 0.738 (−0.176 ± 0.020) | 0.887 (−0.026 ± 0.003) |

Shuffling the evidence costs 0.16–0.18, so the model uses it. Masking verdict
words costs at most 0.03, so it does not just read "false" off the passage.
With shuffled evidence, though, it still scores close to the claim-only
baseline (0.780 vs 0.778 on test_time; 0.738 vs 0.683 on NewsMeter): part of
the in-domain score comes from the claim text alone.

**Training mix: no NEI fact-check pairs.** The SHA-256s of both arm files
match the report the notebook re-checked. All 2,390 NEI rows per arm are FEVER
rows (1,112 from the balanced share + 800 extra) or Hindi `fever-mt` rows (478).
**0 rows** come from the NEI pair source. The fact-check share is
1,582 SUPPORTS / 2,383 REFUTES only.

**X-Fact (reported, not judged): unchanged from Stage 3, and the shuffle check
still fails.**

| Metric | Claim-only | Task 1.2 Hindi | Stage 3 | Stage 3b | Stage 3b control |
|---|---:|---:|---:|---:|---:|
| X-Fact test macro-F1 | 0.441 | 0.358 | 0.391 ± 0.031 | 0.398 ± 0.037 | 0.354 ± 0.023 |
| … with shuffled evidence | same | 0.521 | 0.538 | 0.542 ± 0.006 | 0.521 |
| X-Fact test, predicted REFUTES rate (gold 0.585) | 0.799 | 0.079 | 0.095 | 0.112 ± 0.046 | 0.075 |
| X-Fact OOD macro-F1 | 0.505 | 0.245 | 0.276 ± 0.028 | 0.279 ± 0.036 | 0.240 ± 0.021 |
| … with shuffled evidence | same | 0.522 | 0.522 | 0.523 ± 0.005 | 0.505 |
| X-Fact Hindi REFUTES recall (= predicted REFUTES rate) | 0.745 | 0.027 | 0.148 ± 0.040 | 0.143 ± 0.056 | 0.025 ± 0.021 |
| … with shuffled evidence | same | 0.687 | 0.895 | 0.908 ± 0.034 | 0.649 |

Shuffled evidence again beats real evidence for every model, by 0.14–0.24 macro-F1
for Stage 3b, so the X-Fact gains are not shown to be real (see Stage 3 for why).
X-Fact Hindi is all REFUTES and is not an accuracy result.

**Limitation: Stage 3b rarely abstains on fact-check-style text.** On
`test_time_3way` (test_time plus 500 claim + unrelated-passage pairs), it calls
only **0.103 ± 0.015** of the unrelated pairs NEI. The start model calls
0.983 ± 0.010 of them NEI and the control 0.979 ± 0.008. NEI precision there is
0.82: when Stage 3b says NEI it is usually right, but it mostly gives SUPPORTS
or REFUTES, whatever the passage says. A high score on this set would mean little
(the overlap shortcut reaches it), but a low one does show the problem. The rehearsal
restored NEI on FEVER-style text, not on fact-check-style text. In the pipeline, the
relevance floor has to catch these cases (see the re-check under Task 1.5), and
Task 1.4 is to teach this kind of NEI without the overlap shortcut.

### Production verifier

`configs/pipeline.yaml` now uses **Stage 3b, seed 2026**
(`artifacts/nli_factcheck/best`, git-ignored). Its combined-dev macro-F1 was the
highest of the three seeds (seed 2026: 0.926; 42: 0.924; 13: 0.921). The pick
uses the dev set, not any test set. MLflow training run
`df5a9222219c4b4ebd12dcdab45bff8c`. Model fingerprint `d04da90d…0f74`, which
matches `results/factcheck_stage3b/seed-2026/factcheck/trained.json`. To
download it, take `stage3b/seed-2026/factcheck/best/` from the private
`verifact-factcheck-stage3b-state` dataset (v21).

## Retrieval relevance floor (Task 1.5)

Offline tests cover abstention with no NLI call, the score boundary, and the
unchanged null-floor verdict path. See the README for the label, tuning, and
comparison commands.

**Enabled (2026-12-01):** `retrieval.min_rerank_score: -0.37` in
`configs/pipeline.yaml`. Re-ranker `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
pinned at commit `1427fd652930e4ba29e8149678df786c240d8825`. Verifier
`artifacts/nli_hindi/best` (stage 2). Corpus: 1,781 passages. MLflow run
`1f2aee977d7747a58da5bfc626e8f3b2` (local `mlruns/`, not committed). Report:
`data/relevance/tuning.json`. Labels: `data/relevance/kb_pairs_to_label.csv`.

The floor is the KB threshold. The tuner reported -0.369701505 (the lowest score it
keeps); -0.37 keeps exactly the same KB passages. Rounding to -0.3697 would drop
the relevant passage that sits on the threshold.

| Tuning set | Threshold | Precision | Recall | F1 | n |
|---|---|---|---|---|---|
| KB, top-5 retrieved passages for 58 claims (used) | -0.370 | 0.741 | 0.943 | 0.830 | 290 |
| FEVER dev, English only | -2.769 | 1.000 | 1.000 | 1.000 | 100 |
| Combined | -0.935 | 0.783 | 0.952 | 0.859 | 390 |

Recall of relevant KB passages at -0.37, by language: English 63/63 (1.00),
Hindi 46/49 (0.94), Hinglish 40/46 (0.87). Median score of relevant passages:
English 7.9, Hindi 6.5, Hinglish 2.5.

**Eight-claim comparison, floor off vs on (correct verdicts lost: 0):**

| Claim | Lang | Expected | Floor off | Floor on (-0.37) | Changed | Correct |
|---|---|---|---|---|---|---|
| 500 रुपये के नोट अब वैध मुद्रा नहीं हैं। | hi | FALSE | FALSE | FALSE | no | yes |
| Rs 500 notes are no longer legal tender in India. | en | FALSE | FALSE | FALSE | no | yes |
| Ranchi is the capital of Bihar. | en | FALSE | FALSE | FALSE | no | yes |
| रांची झारखंड की राजधानी है। | hi | TRUE | TRUE | TRUE | no | yes |
| Chandrayaan-3 failed to land on the Moon. | en | FALSE | FALSE | FALSE | no | yes |
| Taj Mahal Mumbai mein hai. | hi-Latn | FALSE | FALSE | FALSE | no | yes |
| Water boils at 50 degrees Celsius at sea level. | en | FALSE | UNVERIFIED | UNVERIFIED | no | no (numeric reasoning, Task 1.4) |
| Donald Trump is the prime minister of India. | en | – | FALSE | FALSE | no | yes |

The Trump claim is FALSE with and without the floor. Its top passage, from the
Prime Minister of India article ("…is the current prime minister of India,
serving since 26 May 2014"), scores 5.83, so the floor keeps it and the verifier
refutes the claim. It was expected to become UNVERIFIED ("no relevant evidence
found"), but it has relevant evidence. None of the eight claims triggers that
abstention path; only the unit tests in `tests/test_relevance_floor.py` cover it.
The floor did remove two unrelated passages (climate change, -5.2 and -5.8) for
the water claim, without changing its verdict. The combined threshold (-0.935)
gives the same eight verdicts.

Caveats:
1. Hinglish relevant passages score much lower than English ones (median 2.5
   vs 7.9), so the floor may drop some relevant Hinglish evidence (6 of 46
   relevant Hinglish KB passages fall below it). Revisit with per-language
   thresholds in Task 1.6.
2. The FEVER tuning set had no Hindi pairs (the machine-translated Hindi dev set
   was lost with the Colab session, so `relevance.optional_fever_inputs` skips
   it), and its negatives, taken from unrelated claims, were trivially separable
   (F1 1.0). So the threshold is taken from the KB set.
3. The KB labels were pre-suggested by Claude Code and reviewed by the
   maintainer, who changed 4 of 290 suggestions (98.6% agreement). The
   suggestions are kept in the CSV next to the final `relevant` column.

**Re-check with the Stage 3b verifier (2026-12-04).** Same floor (−0.37), same
pinned re-ranker and same 1,781-passage KB. The index was rebuilt from the
unchanged corpus. Outputs are in `results/relevance_stage3b/`.

*Eight demo claims* (`demo_stage3b.json`): correct verdicts lost 0, and
the floor changes nothing. One verdict improves over the stage-2 verifier: "Water boils at
50 degrees Celsius at sea level" is now FALSE (was UNVERIFIED), refuted by the
"Boiling point of water" passage (re-rank score 4.38).

*Eight fact-check-style claims with no evidence in the KB*
(`configs/relevance_factcheck_claims.yaml`, `factcheck_style_*.json`): viral
posts about specific events (a Bihar bridge collapse, a leopard in a Mumbai
metro station, a Delhi Metro fire, a petrol pump strike in Jharkhand…) in
English, Hindi and Hinglish. The KB has pages on the places and people they
name, but nothing about the events, so the right answer is UNVERIFIED.

| Verifier | Floor off | Floor on (−0.37) |
|---|---|---|
| Stage 2 (`nli_hindi`) | 8 UNVERIFIED | 8 UNVERIFIED |
| Stage 3b | **7 FALSE**, 1 UNVERIFIED | 8 UNVERIFIED ("no relevant evidence found") |

Without the floor, Stage 3b refutes "a leopard in a Mumbai metro station" with
a passage about the 2008 Mumbai attacks, and the Bihar bridge claim with the
Bihar article. That matches its 10% NEI rate on `test_time_3way`. The floor
removes all of these: the best passage scored −3.6 to −8.9, far below −0.37,
while the relevant demo passages score +3.3 to +10.9.

*Where the floor cannot help* (`kb_pairs_verifier_check.json`, the 290 labelled
KB pairs). The floor keeps 52 irrelevant passages, mostly about the same entity as the
claim. On those, Stage 3b gives a SUPPORTS/REFUTES verdict at the 0.6 claim
threshold for 39 (75%), against 21 (40%) for the stage-2 verifier. On the
80 irrelevant passages the floor drops, Stage 3b would have given a verdict on 44,
against 2 for stage 2. So with the new verifier the floor carries more of the load.

**The floor is not re-tuned.** It is a re-ranker score, tuned on relevance
labels, so the verifier change does not move it. Raising it barely helps
(`kb_floor_sweep.json`):

| Floor | Relevant kept (en / hi / hi-Latn) | Irrelevant kept | Precision |
|---|---|---:|---:|
| −0.37 (current) | 63 / 46 / 40 | 52 | 0.741 |
| 1.0 | 62 / 45 / 29 | 42 | 0.764 |
| 2.0 | 56 / 40 / 26 | 32 | 0.792 |
| 3.0 | 54 / 38 / 19 | 24 | 0.822 |

Removing 20 same-topic irrelevant passages would cost 36 relevant ones (14 of
them Hinglish). These passages are a verifier problem, not a retrieval one.
They go to Task 1.4 (same-topic NEI) and Task 1.6 (per-language thresholds,
calibration).

## Debiasing challenge sets (Task 1.4, deferred; known limitations)

Task 1.4 stopped after Step A on 2026-12-04, when model work was frozen for
Phase 3 (deployment). No debiasing data was trained on and there is no Stage 4.
The challenge sets and the "before" scores are recorded here because they show
what the production verifier gets wrong.

**Sets.** Built by `scripts/build_challenge_sets.py` (`configs/challenge_sets.yaml`).
They use only test-period and NewsMeter articles, FEVER dev and the Hindi test
set. The rows stay in git-ignored `data/processed/challenge/`, because they quote
publisher text. Every set is paired, so a model that reads only the claim, or
only the evidence, scores about 0.5. The leak audit found 0 overlaps with the
Stage 3b mix, combined dev, fact-check train/dev, FEVER train or Hindi train.
Build report: `results/challenge_sets/build_report.json`.

| Set | Pairs (rows) | en / hi pairs | What a pair is |
|---|---|---|---|
| Same-topic NEI | 192 (384) | 125 / 67 | One claim with its own evidence (S or R) and with an unrelated window from another article on the same people/event (NEI), matched on word overlap |
| Numbers/dates | 158 (316) | 125 / 33 | A SUPPORTS claim and a copy with one number changed (REFUTES); in 39 pairs the SUPPORTS row writes the same value differently |
| Indirect denial | 95 (190) | 70 / 25 | Same window: original claim REFUTES, its corrected statement SUPPORTS (26 pairs with an affirmative correction) |
| Repeat-then-debunk | 150 (300) | 90 / 60 | As for denial (58 affirmative pairs) |

Shortcut baselines, as accuracy:
- **Same-topic:** claim-only 0.48, word overlap 0.51.
- **Numbers:**
  - "contains a number" 0.55;
  - digit-string match 0.87;
  - value match 0.99 (by construction).
- **Denial / repeat:**
  - claim-only (trained on the Stage 3b mix) 0.68 / 0.69;
  - negation-word rule 0.84 / 0.80, which falls to 0.50 on the affirmative pairs.

**Before scores.** Stage 3b seed 2026 (production) and the Task 1.2 Hindi model,
seed 2026. Raw numbers are in `results/challenge_sets/before.json`, with Wilson 95% intervals on en+hi.

| Set | Metric | Stage 3b s2026 | Task 1.2 s2026 |
|---|---|---|---|
| Same-topic | macro-F1 (3-way) | 0.536 | 0.546 |
| Same-topic | confident verdict on the NEI half (p ≥ 0.6) | **0.792** [0.729, 0.843] | 0.036 [0.018, 0.073] |
| Same-topic | S/R recall on the own-evidence half | 0.932 [0.888, 0.960] | 0.328 [0.266, 0.397] |
| Numbers | macro-F1 | 0.819 | 0.751 |
| Numbers | accuracy on changed counts / changed years | 0.57 / 0.70 | 0.48 / 0.60 |
| Denial | macro-F1 | 0.979 | 0.523 |
| Repeat-then-debunk | macro-F1 | 0.983 | 0.529 |

**Known limitations of the production verifier**
1. **Same-topic passages get confident verdicts.**
   - On the NEI half, Stage 3b gives a confident SUPPORTS or REFUTES on 79%
     of passages that are about the right people or event but don't address
     the claim (en 0.77, hi 0.84).
   - The relevance floor doesn't help here, because these passages are
     relevant to the topic.
   - So in production, an UNVERIFIED claim can come out as TRUE or FALSE
     when the knowledge base holds only a same-topic passage.
   - The Task 1.2 model has the opposite problem: it abstains on almost
     everything, including real evidence.
2. **Changed numbers are often missed.**
   - When a count is changed, the claim is called REFUTES only 57% of the time.
   - For a changed year it is 70%.
3. **Denial and repeat-then-debunk are fine on the easy cases.**
   - Both score ~0.98, but the pairs only include windows that the NLI screen
     already handles.
   - The harder indirect denials (606/633 windows marked "no contradiction")
     are not measured.

**Caveats**
- The 80-row spot check of sets 1, 3 and 4 was not completed before the freeze,
  so label noise in the sets is unmeasured.
- A stricter set-1 donor filter is in the code: `same_story_checks`, which
  excludes donor articles with a similar headline or a shared media ID. It would
  remove 15 of the 192 NEI rows (12 en, 3 hi), all through the headline check,
  and about half of those look like real same-story duplicates. The recorded
  sets and scores were built before this filter (the build report's config has
  no `same_story_checks`). A rebuild would change them slightly.

## Serving: ONNX parity and latency (Task 3.1, M1)

Run on 2026-12-05 on the development laptop: Ryzen 5 7530U (AVX2, no VNNI), 12 vCPUs,
2 inference workers × 6 threads. Files: `results/serving/onnx_parity.json`,
`results/serving/loadtest_laptop.json`. Config: `configs/serving.yaml`.

### ONNX parity (pre-registered gates)
The gates were fixed in the M1 plan before any run. Each model is served as int8 only if all its
int8 gates pass **and** int8 is at least 15% faster than fp32; otherwise fp32. The chosen ONNX
file must also beat PyTorch, or the model stays on PyTorch. Macro-F1 averages only over the
labels present in each set (test_time has no NOT ENOUGH INFO rows).

**Verifier** (mDeBERTa-v3, Stage 3b seed 2026): every gate passes.

| Set | n | fp32 vs PyTorch: max prob diff / same label | int8 vs PyTorch: same label / same side of 0.6 | Macro-F1 PyTorch / fp32 / int8 |
|---|---|---|---|---|
| FEVER dev | 1,000 | 2.7e-5 / 100% | 99.8% / 99.8% | 0.891 / 0.891 / 0.893 |
| Hindi test | 399 | 1.7e-5 / 100% | 99.5% / 99.7% | 0.822 / 0.822 / 0.819 |
| test_time | 500 | 3.1e-5 / 100% | 99.6% / 100% | 0.964 / 0.964 / 0.967 |

Latency at the production shape (3 pairs per call, median of 60 calls): PyTorch 443 ms,
ONNX fp32 372 ms, ONNX int8 360 ms. int8 is only 3% faster than fp32, so **fp32 is served**.

**Re-ranker** (mmarco-mMiniLMv2 cross-encoder): 290 labelled KB pairs plus the fused top-50
candidates of the 66 relevance claims (3,590 pairs).

| vs PyTorch | Spearman | Max score diff | Floor-decision flips | Claims whose kept evidence changes | ms per claim (50 pairs) |
|---|---|---|---|---|---|
| PyTorch | | | | | 3,505 |
| ONNX fp32 | 1.0000 | 2e-5 | 0 | 0 / 66 | 5,610 |
| ONNX int8 | 0.9968 | 1.48 | 21 (0.58%, gate ≤ 0.5%) | 8 / 66 | 4,489 |

int8 fails the floor-flip gate, and ONNX fp32 is slower than PyTorch, so the **re-ranker stays on
PyTorch**.

**End to end** (ONNX fp32 verifier + PyTorch re-ranker vs all-PyTorch, 66 relevance messages):
0 verdict changes, 0 claim-label changes.

**Findings worth knowing:**
- **Full-model dynamic int8 is unusable for this verifier.** Quantising every weight MatMul left
  31% of labels unchanged. With `reduce_range=True` (7-bit weights, ONNX Runtime's fix for u8s8
  saturation on non-VNNI CPUs) it was still only 55% (FEVER 75%, Hindi 35%; 200 pairs). The int8
  file therefore quantises only the embeddings and the attention-output projections.
- **Dynamic int8 scores depend on the batch.** The activation scale is set per batch, so changing
  only the batch grouping (sorting by length) moved the re-ranker's floor flips from 16 (0.45%,
  passing) to 21 (0.58%, failing). fp32 is unaffected.
- **ONNX is slower than PyTorch for the cross-encoder, and the cause is not known.** Batching by
  length gained only ~4%, and ONNX Runtime's transformer optimiser found no attention pattern to
  fuse in the TorchScript graph. (Corrected in M1.5: this first said "on long inputs". The real
  pairs are short: a claim plus a corpus passage is 187 tokens at the median and 211 at the 90th
  percentile, with only 0.2% over 256. So long sequences can't explain the gap.)
- Every number here is from one AVX2 CPU. int8 behaviour depends on the instruction set, so parity
  must be re-run on the deployment host (M3).

### Latency (Locust, 66 relevance messages, constant(0) wait)

| Backend | Mode | Users | p50 | p95 | Requests/s | Failures |
|---|---|---|---|---|---|---|
| ONNX verifier + PyTorch re-ranker (served) | uncached | 2 | 7.5 s | 9.2 s | 0.26 | 0 |
| | | 4 | 15.0 s | 16.0 s | 0.27 | 0 |
| | | 8 | 30 s | 30 s | 0.26 | 7 / 23 (504) |
| | cached | 2 / 4 / 8 | 3 / 6 / 13 ms | 5 / 8 / 16 ms | ~600 | 0 |
| All PyTorch | uncached | 2 | 8.7 s | 10.0 s | 0.23 | 0 |
| | | 4 | 17.0 s | 22.8 s | 0.22 | 0 |
| | | 8 | load shed | | | 15 × 504, 1,038 × 503 |
| | cached | 2 / 4 / 8 | 3 / 6 / 12 ms | 4 / 8 / 16 ms | ~610 | 0 |

- **Restated target.** The M1 plan's 3.0 s uncached target was not met. Meeting it would mean
  changing the frozen pipeline, so the target is restated:
  - uncached **~7.5 s p50 / 9.2 s p95 at 2 concurrent requests** on a 12-vCPU laptop;
  - cached **≤ 16 ms p95**;
  - both to be re-measured on the deployment host in M3. The free hosts under consideration have
    2–4 vCPUs, so uncached latency there will likely be much worse.
- **Throughput.** It stays at ~0.26 requests/s from 2 users up, so the CPU is already saturated at
  2 concurrent requests, and more users only queue. The re-ranker dominates: scoring 50 candidates
  (about 190 tokens each) per claim takes ~3.5 s.
- **Overload.** In the all-PyTorch 8-user run, timed-out requests kept running and held their slots,
  and the zero-wait Locust users filled the queue, which caused the instant 503s. Since then,
  timed-out requests stop at the next stage boundary (see `docs/serving.md`).
- **Log privacy on the real server:** 0 of the 66 messages appear in ~109,000 log lines.

## Re-rank depth (M1.5)

Question: can the cross-encoder, which dominates CPU latency, score fewer candidates without losing
evidence? Measured on 2026-12-05 with `scripts/measure_rerank_depth.py`
(`results/serving/rerank_depth.json`; grid and rule in `configs/serving.yaml`, fixed before the run).

**Rule (pre-registered).** Propose the setting with the lowest simulated-2-vCPU single-user latency
that meets all three limits:
- 0 lost demo verdicts;
- ≤ 1 relevant KB passage lost from the kept evidence (290 labelled pairs, 58 claims, 158 relevant;
  117 kept at the baseline);
- ≤ 3 verdict changes on the 66 parity messages.

Single-user means one request at a time. On the laptop that is the serving thread count (6). The
simulated 2-vCPU host is a process pinned to logical CPUs 0 and 1 with 2 threads (20 messages).

| Setting (depth[+dense extra] / max length) | Pairs re-ranked | Laptop p50 / p95 | 2-vCPU p50 / p95 | Cross-encoder ms per claim (laptop / 2-vCPU) | Relevant lost / gained | Verdict changes | Lost demo verdicts | Rule |
|---|---|---|---|---|---|---|---|---|
| 50 / 512 (today) | 50 | 3.75 s / 5.00 s | 7.29 s / 8.04 s | 3,088 / 5,607 | — | — | — | baseline |
| 30 / 512 | 30 | 2.57 s / 3.17 s | 5.22 s / 5.49 s | 1,800 / 3,566 | 4 / 4 | 1 | 0 | fails: lost relevant |
| 20 / 512 | 20 | 1.59 s / 2.12 s | 3.90 s / 4.21 s | 1,115 / 2,213 | 7 / 3 | 0 | 0 | fails: lost relevant |
| 20 + 10 dense / 512 | 20.7 | 1.60 s / 2.16 s | 4.04 s / 4.46 s | 1,141 / 2,469 | 6 / 5 | 1 | 0 | fails: lost relevant |
| 15 + 10 dense / 512 | 17.0 | 1.43 s / 2.05 s | 3.37 s / 4.04 s | 829 / 1,894 | 6 / 5 | 1 | 0 | fails: lost relevant |

**Decision: 50 / 512 stays.** It is the default: `retrieval.rerank_depth`, `rerank_dense_extra`
and `reranker_max_length` are all null. The options remain in the config for M3, where a 2–4 vCPU
host may make the trade-off worth revisiting.

**Why the smaller settings lose evidence: cross-lingual passages.** Almost every lost passage is a
Hindi Wikipedia passage for an English or Hinglish claim. BM25 cannot match across scripts, so these
passages come from one retriever only, get a single list's RRF score, and sit at fused ranks 22–47.
The cross-encoder then ranks them into the kept top 3. Adding the dense top 10 ("+10 dense") does
not reach them, because e5 itself ranks them 11–31:

| Lost at 20 + 10 dense | BM25 rank | Dense rank | Fused rank |
|---|---|---|---|
| kb-en-10 · wiki-hi-ताजमहल#0 | — | 31 | 43 |
| kb-en-12 · doc-mangalyaan-hi#0 | — | 13 | 27 |
| kb-en-13 · wiki-hi-ISRO#1 | — | 11 | 22 |
| kb-en-18 · wiki-hi-भारतीय_संसद#0 | — | 22 | 40 |
| kb-hi-Latn-02 · wiki-hi-RBI#0 | 24 | — | 40 |
| kb-hi-Latn-10 · wiki-hi-मंगलयान#0 | — | 31 | 47 |

The dense extras did rescue `kb-hi-12 · wiki-en-Ranchi#0`, lost at depth 20. Keeping the others
would take roughly the dense top 30, close to re-ranking all 50. A better first stage for
cross-lingual queries (e.g. a translated BM25 query) would help more than a deeper re-rank;
that is Phase 2 work.

**max_length 256 was dropped before the full run.** A claim plus a corpus passage is 187 tokens at
the median (90th percentile 211); only 0.2% of pairs exceed 256. On a 3-claim smoke run, 256 showed no latency
difference and no floor-decision changes, so the full grid measured 512 only.
`retrieval.reranker_max_length` stays as an option.

**Refreshed checks at the shipped setting (50 / 512)**, re-run after the M1.5 code changes:
- **Parity end to end:** ONNX fp32 verifier + PyTorch re-ranker against all-PyTorch: 0 of 66 verdicts
  and 0 claim labels change.
- **Load test** (same method as M1; the timeout checkpoints from M1 were in place for the first time):

| Backend | Mode | Users | p50 | p95 | Requests/s | Failures |
|---|---|---|---|---|---|---|
| ONNX verifier + PyTorch re-ranker (served) | uncached | 2 | 6.5 s | 8.0 s | 0.31 | 0 |
| | | 4 | 12.0 s | 14.0 s | 0.31 | 0 |
| | | 8 | 25.0 s | 28.0 s | 0.30 | 0 |
| | cached | 2 / 4 / 8 | 2 / 4 / 9 ms | 3 / 5 / 10 ms | ~870 | 0 |
| All PyTorch | uncached | 2 | 6.4 s | 7.3 s | 0.32 | 0 |
| | | 4 | 12.0 s | 14.0 s | 0.32 | 0 |
| | | 8 | 26.0 s | 30.0 s | 0.30 | 1 / 25 (504) |
| | cached | 2 / 4 / 8 | 2 / 4 / 9 ms | 3 / 5 / 10 ms | ~875 | 0 |

- **Overload behaviour is fixed.** At 8 users, all-PyTorch now shows 1 timeout (504) and 8 brief 503s
  in the server log. In M1 it was 15 × 504 and 1,038 instant 503s. Timed-out requests now stop at the
  next stage and free their slot.
- **Run-to-run variation is large on a laptop.**
  - This run is ~1 s faster than M1 at 2 users (6.5 s vs 7.5 s p50) with the same pipeline and code
    path, likely because fewer other programs were running.
  - The ONNX verifier's M1 lead over PyTorch (7.5 vs 8.7 s) is within that noise here (6.5 vs 6.4 s).
    The verifier is a small share of a request; the re-ranker dominates.
  - Treat these as the laptop's order of magnitude. M3 measures the real host.
- **The M1 restated target still holds:** about 7.5 s p50 / 9.2 s p95 uncached at 2 concurrent
  requests, cached ≤ 16 ms p95. `results/serving/loadtest_laptop.json` now holds this run; the M1 run
  is in git history.
- **Log privacy:** 0 of the 66 messages appear in ~156,000 log lines.

**The one verdict change, `relevance_claims:hi-12`** (रांची बिहार की राजधानी है।, "Ranchi is the
capital of Bihar", which is false):
- **Baseline (depth 50): FALSE, right but by luck.** The verifier says SUPPORTS 0.998 for
  wiki-en-Ranchi#0 ("capital of Jharkhand", and it mentions "South Bihar") and 0.876 for
  wiki-hi-झारखण्ड#0. The FALSE comes from wiki-en-Jaipur#0, labelled **not relevant**
  (REFUTES 1.000).
- **Depth 30 and the union settings: TRUE, wrong.** The Jaipur passage falls out (fused rank > 30)
  and doc-ranchi#0 enters (REFUTES 1.000, correct), but the two wrong SUPPORTS outweigh it under
  rank weighting.
- **Known limitation of the frozen verifier:** for a Hindi claim that names the wrong state, it says
  SUPPORTS to passages naming the right one.

## Container image (Task 3.2, M2)

Measured 2026-12-05/06 on the laptop (Docker Desktop 29.10, WSL2 VM with 12 vCPUs, 8 GB). The image
was built from the M2 working tree (its `GIT_SHA` label is the base commit, `cb59ee2`) and serves bundle
`ritikesh666/verifact-models@c6f0a58`. Files: `results/serving/image_check_{amd64,arm64}.json`,
`docker_start.json`, `arm64_emulation.json`.

| | amd64 | arm64 |
|---|---|---|
| Image size (uncompressed / compressed) | 2.15 GiB / 506 MB | 1.97 GiB |
| Build time, no cache | 5.1 min | 16.6 min (QEMU emulation) |
| No-secrets check (`scripts/check_image.py`) | pass: 42,796 files, no findings | pass: 43,001 files, no findings |
| Runs as | uid 10001 (`verifact`) | uid 10001 |

- **What the size is.** CPU torch is 809 MB of the 1.6 GB virtualenv; transformers, scipy (a
  sentence-transformers dependency), onnxruntime and sympy (a torch dependency) are the next 0.4 GB.
  Using the PyTorch CPU index instead of PyPI keeps the CUDA libraries (several GB) out.
- **No secrets.** The check searched every file, the image config and the layer history for the exact
  HF_TOKEN values (the read-only one in `.env` and the one in the shell), for token-shaped strings
  and for model, data and key files. It also checked the running container's environment, and the
  container log was searched for both values. HF_TOKEN reaches the container only as
  `/run/secrets/hf_token`.
  - Rule refinements found by the first run: library sample models (`onnxruntime/datasets/*.onnx`) and
    certifi's public CA bundle are not our files. transformers ships a token-shaped string on purpose,
    for Hugging Face's sandboxed CI Hub, in `testing_utils.py`; only that file is excused.

**Start times** (amd64; `scripts/measure_container_start.py`):

| Start | Time to `/health` 200 | Model loading (server log) | Cache volume |
|---|---|---|---|
| Cold: empty `hf-cache` volume, downloads everything | 69.7 min | 69.6 min | 3.08 GB |
| Warm: `docker compose restart api` | **35.4 s** | 27.9 s | 3.08 GB |

- The cold start is the network, not the image. The 16 small bundle files took 7.5 min. Then the
  Hub's xet client fetched the 1.1 GB ONNX verifier at about 0.4 MB/s, with chunk transfers failing
  and being retried, while a plain HTTPS download on the same link ran at 3.7 MB/s. A server with a
  normal data-centre link should take minutes; M3 re-measures it there. It happens once per volume.
- **Only the configured files were downloaded:** the corpus, the index, the PyTorch verifier (the
  `auto` fallback) and the fp32 ONNX verifier. The int8 files and the ONNX re-ranker (about 1.1 GB)
  were skipped. The e5 encoder and the cross-encoder came from their public repos at the pinned
  revisions.
- After the warm start, `/verify` on "Ranchi is the capital of Jharkhand." took 6.0 s uncached on
  ONNX fp32 / PyTorch and returned TRUE. That is in line with the M1 numbers.

**arm64 under emulation.** The arm64 image ran under QEMU on the same cache volume (offline) and
got three messages (English true, English false, Hindi). Verdicts, claim labels and the
evidence passages and their order were identical to amd64. The largest probability difference was
6.7e-6 (the fp32 parity gate is 1e-4), and the largest re-rank score difference 1.1e-5. Emulated
timings (model loading 265 s, 13–16 min per message) say nothing about real ARM hosts. CI builds
and smoke-tests the image on native arm64 runners.

## Deployment host (Task 3.6, M3)

**Live since 2026-12-06: <https://verifact-ritikesh.duckdns.org>** (`/health`, `/version`,
`POST /verify`). Measured commit: `d13626a`. Setup in `docs/deploy.md`, runbook in `docs/operations.md`.

### Architecture

```
merge to main → CI (ruff, pytest, image build amd64 + arm64, smoke test, no-secrets check)
             → Publish image: ghcr.io/the-rogue-developer/verifact-api:sha-<12>
             → Deploy workflow (GitHub environment verifact-production, main only)
                 │ runner joins the tailnet as tag:ci (may reach tag:server:22 only)
                 ▼ ssh deploy@VM: forced command deploy.sh --ci (deploy | rollback | status), host key pinned
internet ──80/443──▶ Caddy (Let's Encrypt) ──▶ api:8000 (uvicorn) ──▶ Redis (cache + rate-limit counters)
                     Azure VM B2als_v2, Central India, Ubuntu 24.04
```

| Part | What | Why |
|---|---|---|
| Host | Azure for Students, Standard_B2als_v2: 2 AMD vCPUs (burstable), 4 GB, x86; Central India, no availability zone; 32 GiB Standard SSD; static IP | Cheapest 4 GB size the subscription may use, nearest region; same CPU type as every earlier measurement. ~$24/month of the $100 credit |
| HTTPS | Caddy, certificate from Let's Encrypt, DuckDNS name; HSTS and security headers; 64 KB body cap | Free domain and automatic certificates. Only Caddy publishes ports (80, 443) |
| SSH | Tailscale only: no port 22 in the Azure NSG; ufw allows 22 on `tailscale0` only | Nothing but HTTP(S) is reachable from the internet, not even for CI |
| Deploy | `deploy.sh deploy <sha>`: check out the commit's `deploy/` files, pull its image, start it, wait for Docker's health check | Compose file, Caddyfile and code always match |
| Rollback | Not healthy within the timeout, or > 2 restarts (crash loop): start the previous commit again, exit 1, workflow red. The workflow then checks the public `/health` and that `/version` reports the deployed commit | A bad merge never stays live |
| Monitoring | UptimeRobot on `/health` every 5 minutes | Email when the site is down |

**Start time on the VM:** cold start ~**115 s** to healthy (M2 on the laptop: 35 s warm). A deploy has
about this much downtime: running two versions side by side would need twice the memory.

**Fixed after the first real deploy (this PR):**
- `deploy.sh` failed when run as `sudo -u deploy` from `/home/azureuser`, because `docker compose` can't
  start in a directory it can't read. It now does `cd /opt/verifact` first; a test runs it from a
  mode-000 directory.
- The workflow's GitHub environment is `verifact-production`, where the secrets are.
- Caddy's access log recorded the `X-API-Key` header in clear text: Caddy redacts only
  Cookie/Authorization headers by itself. Checked with the pinned Caddy 2.11.9 image; a log filter now
  deletes the header (tested the same way, plus a config test).

### Latency on the host (2026-12-06)

From the development laptop (home connection, India) through the internet, Caddy and TLS, with the
66 relevance messages and the load-test API key. *Server* = the API's own `latency_ms` in each response;
it includes waiting for the inference slot. *Client* = Locust, from sending the request to receiving
the whole response. Files: `results/serving/loadtest_azure.json` (main run, 12:40–12:50 UTC) and
`loadtest_azure_cached.json` (cached re-run, `--cached-only`).

Load was kept modest on the shared server: uncached at 1 and 2 users (`--users 1 2`, so one of the two
queue places stays free for real users), cached at 1 request/s per user.

| Mode | Users | OK / sent | Server p50 / p95 / max | Client p50 / p95 | Failures |
|---|---|---|---|---|---|
| uncached | 1 | 33 / 33 | **8.0 s / 10.1 s** / 28.6 s | 8.3 s / 18 s | 0 |
| uncached | 2 | 21 / 33 | **16.7 s / 18.5 s** / 19.6 s | not meaningful: Locust's percentiles include the 12 instant failures | 12 no response, in 1 s at 12:48:58 |
| cached (re-run) | 2 | 60 / 60 | **1.6 ms / 2.9 ms** / 3.3 ms | 130 ms / 280 ms | 0 |
| cached (re-run) | 4 | 103 / 103 | **1.6 ms / 2.9 ms** / 106 ms | 250 ms / 1.9 s | 0 |

- **Uncached, one user: 8.0 s p50.** M1.5's simulated 2-vCPU host predicted 7.3 s p50 / 8.0 s p95:
  the p50 is within ~10%, the p95 (10.1 s) is higher. 31 of 33 requests took ≤ 10.1 s. The two outliers (17.3 s and 28.6 s, server time)
  include slot waiting; a real user's request ahead in the queue, or CPU-credit throttling of the
  burstable VM, would both look like this, and the client can't tell which.
- **Uncached, two users: ~2× the latency.** There is one inference slot (memory), so each request
  waits for the other: 16.7 s p50 ≈ 2 × 8 s. Throughput stays at one request per ~8 s.
- **Cached: the API answers in ≤ 3 ms (p95).** The client-side times are the laptop's network, not
  the server. Breakdown of single cached requests:
  - On a kept-alive connection, a request is one round trip plus the server time: time to first
    byte minus server time was 86–181 ms over 10 requests. The 2.8 KB body arrives in < 1 ms. TCP
    connect, also one round trip, is 110–170 ms from this laptop.
  - A new connection adds DNS (1–26 ms), TCP (110–265 ms) and TLS (115–630 ms). One handshake took
    **7.5 s**, and one TCP connect 2.3 s. Those are the backoff times of retransmitted packets
    (1 + 2 + 4 s), i.e. packet loss on the path.
  - The same laptop's link is slow and jittery to a neutral host as well: to Cloudflare's edge, TCP
    connect took 86–333 ms and one request took 1.9 s.
  - Locust reuses one connection per user (a `requests` session), and the client is idle at 4
    requests/s. So the 1.9 s p95 at 4 users is the client's network path (loss and retransmits), not
    server latency. Server-edge latency can be read from Caddy's per-request `duration`
    (`docs/operations.md`).
  - Once, server time for cached requests rose to 93–328 ms for ~10 s: the API was sharing both
    vCPUs with someone's uncached request at that moment.
- **Errors.**
  - **503: 1**, in the first cached run. Cache misses (see the next bullet) were in flight with 4 users,
    and the slot plus both queue places were full. That's load shedding working as configured
    (`max_queue: 2`).
  - **No response: 20** (12 at the end of the 2-user uncached run, 8 at the start of the first cached
    run), all within ~7 s (12:48:58–12:49:05 UTC). The API didn't restart (`started_at` unchanged) and
    no deploy ran. Given the packet loss above, the laptop's link is the likely cause, but this isn't
    proven from the client.
  - The 12 messages lost there were never cached. They were computed during the first cached run
    (5 "expected a cache hit" failures, server p95 9.4 s), which is why the cached phase was re-run
    with `--cached-only` (warm-up: 64 hits, 2 misses, then 0 failures).
- **Rate limits work as configured** (`results/serving/ratelimit_azure.json`):
  - Anonymous `3/minute`: four keyless requests within ~6 s (an already-cached message) got
    200, 200, 200, **429 with `Retry-After: 58`**. The limiter runs before the cache, so cached
    requests count too.
  - API key `600/minute`: no 429 in any keyed run; the peak was 4 requests/s = 240/minute.
  - The daily limits (60 and 20,000) were not exercised.

### ONNX parity on the host

*Pending:* run by hand on the VM with `deploy/parity.sh` (FEVER dev and the Hindi test only,
`docs/deploy.md` Part 3). The report will be `results/serving/onnx_parity_azure.json`, compared below
with the laptop's numbers for the same two sets.

### Known limitations of the deployment

1. **Uncached latency is ~8 s (p50) for a single user**, and a second concurrent user waits for the
   first (one inference slot): ~17 s. The cross-encoder re-ranker dominates (M1.5: every smaller
   re-rank depth loses cross-lingual evidence). Cached answers are instant. Sharing one ONNX session
   between two slots is a ROADMAP follow-up.
2. **Stage 3b is over-confident on same-topic passages that don't address the claim** (see *Known
   limitations of the production verifier*, Task 1.4): when the knowledge base only has such a
   passage, a claim that should be UNVERIFIED can come out TRUE or FALSE. The live API has the same
   behaviour.
3. One VM, no redundancy; downtime during each deploy; the burstable CPU can be throttled after long
   busy periods; DuckDNS for the name. The credit lasts about 4 months at 24/7.

### Serving settings (measured before the deploy)

- **Memory sets the serving settings.** Measured in Docker on the laptop on 2026-12-06:
  - With `max_concurrent_inference: 2` the API holds **4.47 GB** (RSS) idle and peaks at about
    5.0 GiB under 2 requests. Each inference slot loads its own copy of the 1.1 GB ONNX verifier.
  - With one slot it holds **3.26 GB**, including a request.
  - So the host runs **1 slot × 2 threads**, `max_queue: 2` (3 requests × ~8 s stay inside the
    30 s timeout), and **3/minute** for anonymous clients (the host serves ~8 uncached requests a
    minute in total).
  - These settings were checked against the local stack with `run_loadtest.py --url`: 6.0 s p50 for 1
    user, 13.3 s for 2 (one slot, so the second waits), 8 ms cached, and the 4th anonymous request in a
    minute got 429.
  - Sharing one ONNX session between slots is a ROADMAP follow-up.
- **Parity on the host uses FEVER dev and the Hindi test only.**
  - The laptop's parity report also has `test_time` (500 rows of collected fact-check claims and
    article text). That set is **not** run on the server: fact-check article text (`test_time`,
    NewsMeter, the challenge sets) is never copied to the VM, not even temporarily.
  - `check_onnx_parity.py --sets fever_dev hindi_test` reads only those two sets, and `deploy/parity.sh`
    refuses to run if any other file is in its data folder.
  - So the host report's gates cover two sets, not three. Compare it with the laptop's numbers for
    the same two sets.

## User channels (Task 3.4, M5)

### Web page (PR A)

<https://verifact-ritikesh.duckdns.org/>: a static page in `web/`, served by Caddy from the API's own origin,
so no CORS is needed and there is no new server process. It calls `POST /verify` as an anonymous client;
there is no API key in the page.

| | |
|---|---|
| Files | `index.html`, `assets/app.css`, `assets/app.js`, `assets/logic.js`, `favicon.svg`, `robots.txt`: 23.8 KB, ~9 KB gzipped. No build step, no framework, no third-party scripts, fonts, CDNs or analytics |
| Routing | Only `/`, `/assets/*`, `/favicon.svg`, `/robots.txt` are files. Every other path goes to the API exactly as before. Checked with the pinned Caddy image (`tests/test_caddy_routing.py`, run in CI): `/verify`, `/health`, `/version`, `/docs`, `/docs/oauth2-redirect`, `/redoc`, `/openapi.json` and unknown paths all reach the API unchanged |
| Headers on the page | `Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'`, plus `Permissions-Policy`, `Cross-Origin-Opener-Policy`, `Cache-Control: no-cache`, and the existing HSTS / nosniff / no-referrer. The CSP is **not** sent on the API paths: `/docs` (Swagger UI) loads from a CDN |
| Rendering | Server text (claims, evidence) is set with `textContent` only, never as HTML; links only if `http(s)`. A test checks that the page contains no `innerHTML`, inline script, inline style or event-handler attributes |
| Memory | Caddy serves the files: no new process. Caddy now has `mem_limit: 128m` |

**Checked in a browser** (Chrome, against the real Caddyfile with a stub API returning a recorded live
response): the result card, evidence links and licence lines render; **no console messages** (no CSP
violations); a 429 shows "Try again in N s", counts down and keeps the button off until then. Two bugs
found and fixed that way:
- The progress box showed although `hidden`, because `display: flex` overrode it. `[hidden]` now always wins.
- The error message appeared below the fold. It now scrolls into view, which matters on a phone.

**Example claims on the page**, each sent to the live API (anonymously, at most 3 a minute) on
2026-12-06 and returning the expected verdict:

| Example | Language | Verdict | Server time |
|---|---|---|---|
| Ranchi is the capital of Jharkhand. | en | TRUE | 8.8 s (first try: 504, see below) |
| Chandrayaan-3 failed to land on the Moon. | en | FALSE | 9.2 s (first try: 504) |
| Water boils at 50 degrees Celsius at sea level. | en | FALSE | 8.1 s |
| रांची झारखंड की राजधानी है। | hi | TRUE | 16.7 s |
| Taj Mahal Mumbai mein hai. | hi-Latn | FALSE | 22.0 s |

"ताजमहल मुंबई में है।" also returned FALSE (9.8 s) but isn't on the page. "रांची बिहार की राजधानी है" is a
known failure and is never an example (a test enforces both).

**Finding: the first requests after an idle restart time out.** The API had been up ~20 minutes after the
VM came back from a deallocation, with no traffic. The first two uncached requests then got **504 at 30 s**,
and the next ones took 22 s, 17 s, 10 s, 8 s; repeated later, the two 504'd messages took 8.8 s and 9.2 s.
The models seem to need a few real requests to warm up. The page's 504 message says so. Warming up before
reporting healthy is a ROADMAP follow-up (3.6).

**What the page says about data** (checked against the code; `tests/test_web.py` ties the 24 h to `cache.ttl_s`):
- The message is not logged: the API's log lines are limited to a fixed list of fields.
- The claims found in it and the result are cached in Redis memory for up to 24 h, keyed by a hash of
  the message, and not saved to disk (Redis runs with no persistence).
- The rate limiter counts per IP address for up to a day, and Caddy's access log records the IP
  address and User-Agent, not the message.

**Anonymous rate limit raised to 5/minute, 200/day per IP** (from 3/minute, 60/day). Mobile carriers put many
users behind one address (carrier-grade NAT). Overload is still handled by `max_queue` (503 + Retry-After),
not by the rate limit.

### Telegram bot (PR B)

`python -m verifact.bot` in its own image (`Dockerfile.bot`), as the compose service `bot`. It's **off until
turned on** on the server (`COMPOSE_PROFILES=bot` in `.env`; `docs/deploy.md` step 11), so these numbers are
from the image run locally under the production restrictions, not from the live host yet.

| | |
|---|---|
| How it talks | Long polling (`getUpdates`, 50 s): outgoing only, no port or webhook. `POST /verify` to `api:8000` on the private network with its own API key (stored on the server as a hash) |
| Libraries | httpx + PyYAML only (no torch, FastAPI, pydantic or numpy; a test checks the imports). A small client for the 6 Bot API calls it uses instead of a framework: fewer dependencies, easy to mock, every line explainable |
| Image | 207 MB uncompressed (the API image: 2.15 GB in `results/serving/image_check_amd64.json`); same pinned `python:3.12-slim` base; uid 10001; `check_image.py`: 0 findings |
| Container | `read_only`, heartbeat on a 1 MB tmpfs, all capabilities dropped, `no-new-privileges`, `mem_limit: 128m`, user 10001; token and API key as compose `file:` secrets from `/opt/verifact/secrets` (uid 10001, mode 400), since compose can't put `environment:` secrets into a read-only container (incident 2026-12-07, below) |
| Memory | **25.6 MiB** after `/start`, one check and a refused photo (`docker stats`, `tests/test_bot_container.py`) |
| Fairness | One API call at a time, up to 5 waiting in the bot, then "busy". The API's own queue (1 running + 2) can't be filled by the bot alone |
| Per-user limit | 5/minute, 200/day per Telegram user, in the bot's memory (all bot users share one API key, so the API can't tell them apart) |
| Replies | Plain text (nothing from the corpus or the user can be read as formatting); "Checking…" edited into the result; the verdict in the web page's words with the same Hindi subtitles; per claim its best passage, source link and CC BY-SA line; no model scores; fitted to Telegram's 4,096 UTF-16 units |
| Refused | Photos, video, voice, files and stickers ("text only"); a captioned photo ("send the text as a normal message"); groups (the bot leaves); over 2,000 characters |
| Logs | JSON, fixed field list: never the text, a raw Telegram ID or the token. httpx's request logs are cut off (Telegram URLs contain the token) and errors are logged by type only |

**Memory budget on the VM**, from `free -m` and `docker stats` on the host with the API idle (2026-12-07):

| | Measured | Cap |
|---|---|---|
| API | 2,618 MiB | 3,600 MiB |
| Caddy (also serves the web page) | 21 MiB | 128 MiB |
| Redis | 9 MiB | 128 MB of data |
| Host total used / available | 3,031 / 825 MiB of 3,856 | 2 GiB swap, 5 MiB used |
| **Bot (measured locally)** | **~26 MiB** | 128 MiB |

The bot needs about 3% of what's available, so it fits without touching the API's cap or swap.

**Tests:** `tests/test_bot.py` (offline, httpx `MockTransport` for Telegram and the API): the main flow,
commands, media and groups, the per-user limit, one-call-at-a-time and the busy refusal, every API error,
Telegram outages and conflicts (back off, never exit), a rejected token (exit), a crashed worker, shutdown
with waiting users, and the logs (no text, ID, token or key, even in an httpx error that contains the
URL). `tests/test_bot_container.py` (CI image job): the built image, read-only with no capabilities and
128 MB, against a stub Telegram and API: the whole path, clean SIGTERM (exit 0 in under 10 s), healthy
while Telegram is unreachable, exit 2 on a rejected token, nothing secret in the logs.
`tests/test_deploy.py`: `deploy.sh` pulls and health-gates the bot only when it's on, starts it only after
the API is healthy, rolls back a release whose bot fails, keeps the API up when a bot fails on `reload`,
and refuses to change anything when the bot is on but a secret file is missing, empty or has the wrong
owner/mode. `tests/test_deploy_compose.py` (CI image job, added after the incident): `deploy.sh` with the
**real** compose file, Caddy, Redis and bot image; 4 scenarios in ~100 s locally.

**Incident 2026-12-07** (`docs/operations.md`): the first real enable failed inside `docker compose`
(`environment:` secrets can't be written into a read-only container), and because the bot was in the same
`up` as the API, the site went down until the bot was turned off. Fixed by file secrets, starting the bot
only after the API is healthy, and the real-compose test above. On the old compose file that test fails
with the incident's exact error; it also found a second bug (`docker image ls` with two repositories in
`prune`) that would have failed every deploy once the new `deploy.sh` was installed.

## Data store (Task 3.3, M4)

Plan, decisions and the reasons: [`docs/plans/m4.md`](docs/plans/m4.md). PR A is the database and the
check log; PR B is the feedback loop.

### Check log (PR A)

| | |
|---|---|
| Store | Postgres 19 (pinned digest) behind the `db` profile, **off until turned on** on the server (`docs/deploy.md` step 12). Uid 70, `read_only`, no capabilities, `mem_limit: 128m`; only on an internal `data` network shared with the API (the bot and Caddy can't reach it); no published port |
| What is stored | One row per `/verify` that passed the rate limit (also 422/503/504/500; 429s only in the logs, so a flood can't grow the table): time, channel (web / bot / api), status, verdict, language, per claim the label, confidence and passage IDs, latency, model and code versions |
| What is not | The message or claim text, the IP address, a Telegram ID. The message is an **HMAC-SHA256** with a key file only the API can read: repeats can be counted, but a guessed text can't be confirmed (a plain hash of a short forward could be). A test dumps the whole database and searches it for the text |
| Access | The API's role `verifact_app` may only INSERT (no SELECT, UPDATE, DELETE or DDL), from the `data` network only (`pg_hba.conf`), with `statement_timeout` 2 s. Migrations, retention and backups run as the owner over the container's socket. Tested on a live database: 5 of 5 other statements refused |
| Never slows or breaks the API | `/verify` only puts the record on a 1,000-record queue; a writer thread inserts it. Database down or slow: the record is dropped and counted, the writer backs off 30 s. The API doesn't `depends_on` Postgres, and its secrets are a mounted folder (a missing file = check log off, not "can't create the container", the 2026-12-07 lesson). `/health` reports `"database"` but its status code ignores it |
| Deploys | Postgres first, alone; then the migrations (numbered SQL files, checksummed, expand-only; a test refuses DROP, RENAME, ALTER COLUMN, constraints, DML), then the role's password (read inside the container: never in an argument or a log), then the API. A database problem is a warning (exit 0), never a rollback |
| Retention, backups | Rows older than 1 year deleted nightly; then `pg_dump -Fc`, read back before it counts, kept 7 days (never fewer than the newest 3); a systemd timer with `Persistent=true` so a VM that was off catches up. Weekly copy to the laptop's private folder outside the repo |

**Cost per request**, measured with `scripts/measure_checklog.py` in the API image against Postgres with
the production settings (laptop, Docker Desktop, Ryzen 5 7530U; `results/serving/checklog_overhead.json`;
writer figures vary by ~30% between runs):

| | Measured | For scale |
|---|---|---|
| Added to each request (HMAC of the already cleaned message, the record, the queue put) | **0.08 ms** median, 0.21 ms p99 | an uncached check takes ~8 s on the host |
| Writer | 299 rows/s, **1.4 ms CPU per row**, in its own thread | ~1 check per 8 s on the host: about 0.02% of a core |
| API memory | +12 MB for psycopg, +5.5 MB with the connection open (**~18 MB**) | API cap 3,600 MiB |
| Postgres memory | **27 MiB** idle, **31 MiB** after 7,000 rows (`docker stats`) | its cap 128 MiB |
| Disk | 4.3 MB for 7,000 checks with two claims each, indexes included (~0.6 kB a check) | a year at 1,000 checks a day: ~220 MB; the 32 GB disk has room |

**Memory on the VM before turning it on** (`free -m` by Ritikesh during a check, 2026-12-07): 3,856 MiB
total, 2,293 used, **1,563 available**; swap 1,022 of 2,047 MiB used. The plan's rule was "stop if less
than ~150 MiB would be available with Postgres": with ~30–50 MiB for Postgres and ~18 MiB more for the API,
over 1.4 GiB stays available. The 1 GiB in swap is not from M4 (nothing of it runs yet); it looks like
idle API pages pushed out at some point (on 2026-12-06 swap was at 5 MiB). Worth watching: a check that
needs those pages back is slower.

**Memory on the VM with the database on** (`free -m` and `docker stats` by Ritikesh after a few checks,
2026-12-07, PR A live):

| Container | Used | Limit |
|---|---|---|
| API | 2,452 MiB (2.395 GiB) | 3,600 MiB |
| **Postgres** | **41 MiB** | 128 MiB |
| Caddy | 48 MiB | 128 MiB |
| Bot | 27 MiB | 128 MiB |
| Redis | 4 MiB | 128 MB of data |
| Host used / available | 3,036 / **819 MiB** of 3,856 | swap 215 of 2,047 MiB used |

- **Postgres uses 41 MiB,** within the plan's ~30–50 MiB and a third of its cap.
- **Available memory is about where it was without the database:** 819 MiB now, against 825 MiB idle
  on 2026-12-06 (the budget table above).
- **Why "1,563 MiB available" before turning it on isn't comparable:** that figure was taken while the
  API's pages were in swap (1 GiB then, 215 MiB now). When those pages came back, "used" grew by the
  same amount, so the database didn't cost that memory.
- **Far above the plan's stop rule** of ~150 MiB available.
- **Caddy went up from 21 to 48 MiB.** It has more TLS sessions and cached files for the web page now;
  this is still well under its 128 MiB cap.

**Tests:** `tests/test_store.py` (the record has no text field by construction, the SQL names its
columns, the HMAC, channels, the writer: one transaction per record, back-off without a connection
storm, a full queue and a slow database never block `submit`); `tests/test_api.py` (every answer after
the rate limit is logged, 429 is not, no text reaches the fake database, a down or slow database never
delays `/verify` or fails `/health`); `tests/test_migrations.py` (the expand-only rules on 37 example
statements, numbering, CHECKSUMS, append-only, and the exact privileges of `verifact_app`);
`tests/test_deploy.py` (`deploy.sh` with a fake `docker`: order, the password never in an argument or
output, every database failure exits 0 without a rollback, migrations applied once and a changed one
refused, backups checked and pruned, retention before the backup); `tests/test_deploy_compose.py` (the
**real** compose file, Postgres image and API image with its real writer, in CI: 8 scenarios, ~100 s
locally): migrations and a row per check, no text in a full dump, the app role denied 5 of 5, a
rollback across an added column still writes, a stopped database leaves `/verify` under 2 s, and a
missing secret skips the database, not the API.

### Feedback loop (PR B)

| | |
|---|---|
| What users see | 👍/👎 under every result on the web page (then an optional reason and a comment of up to 280 characters) and in the bot (👎 turns the buttons into six reasons; no comments in the bot). A consent line sits next to the buttons, in English with a Hindi subtitle |
| When something is stored | Only when someone rates a check. `/verify` returns a `check_id` (128 random bits, new on every answer); the server keeps that check's claims, labels and passage ids for 24 h (Redis, ~0.8 kB). `POST /feedback` takes only `check_id`, `rating`, `reason`, `comment` (`extra="forbid"`): the claims come from the server's copy, so no client can store arbitrary text |
| What is stored | The check's claims and the comment, **scrubbed** first: phone numbers, emails, links, @handles, UPI IDs, Aadhaar (Verhoeff-checked) and PAN become `[PHONE]`, `[EMAIL]`, `[URL]`, `[HANDLE]`, `[UPI]`, `[ID]`. Names are kept (the named person is the claim). Plus the rating, reason, verdict, labels, passage ids and what kinds were removed; never an IP address, a Telegram ID or who voted |
| One vote per check | Each `check_id` goes to one requester, so `UNIQUE(check_id)` + `ON CONFLICT DO UPDATE` lets a later vote replace the earlier one without storing a voter identity |
| Access | `verifact_app` may INSERT a vote's columns, UPDATE only rating, reason, comment and updated time, and SELECT only `check_id` (the conflict target). It can't read a vote, change `review_status` or delete. On a live database 12 probe statements as that role: only `SELECT check_id` is allowed |
| Honest failures | A vote is written at once (not queued), so `503 "can't be saved right now (nothing was stored)"` is true when the database is down; the page and the bot say so, and the bot keeps its buttons for a retry |
| Retention | Claim and comment text: 180 days (`nightly`), then NULL. The rest of the vote: 1 year, like the check log. Backups: +7 days |
| Review | `deploy.sh export-feedback`: votes older than 24 h (settled), as JSON lines, mode 600, marked `exported` only after the file is in place. Copied weekly to the laptop's private folder outside the repo (a guard refuses a folder inside a git repo); `deploy.sh review accepted|rejected <ids>` records the decision |

**Cost**, measured with `scripts/measure_feedback.py` in the API image against Redis and Postgres with the
production settings (laptop, Docker Desktop; `results/serving/feedback_overhead.json`):

| | Median | p99 | For scale |
|---|---|---|---|
| Added to every `/verify` answer: a check_id, the pending entry (817 bytes), its Redis write (in a worker thread) | **0.47 ms** | 0.91 ms | an uncached check takes ~8 s |
| Scrubbing one claim with a phone number and an email | 0.11 ms | 0.36 ms | only when a vote is stored |
| Scrubbing a 2,000-character message: English / Hindi | 1.0 / 4.7 ms | 2.5 / 14 ms | the longest message `/verify` accepts |
| Storing a vote with 3 claims (scrub, one transaction) | **4.4 ms** | 9.5 ms | votes are limited to 10/minute per IP |
| Disk | ~1.7 kB per vote with 3 claims, indexes included | | 300 votes: 0.5 MB |
| Memory | no new libraries in the API; Redis: <1 MB for a day's pending checks | | Redis cap 128 MB |

**Tests:**
- `tests/test_scrub.py` (66): each kind of detail, plus 29 near-misses that must survive. They include
  "1,40,00,00,000 people", years, dates, prices, amounts after ₹/Rs/INR, 12-digit numbers that fail
  Verhoeff, "Delhi.in 2020", Devanagari digits and Hindi text right next to a detail.
- `tests/test_feedback.py`:
  - the record and its params, the saver's back-off and retry;
  - check_id on every answer;
  - a stored vote is scrubbed and a later one replaces it;
  - 422 for any extra field, 404 for an expired check, 503 that says nothing was stored;
  - its own rate limit, and logs without text.
- `tests/test_bot.py` (+17): the buttons, 👍, 👎 then a reason, each failure's answer, forged and group
  buttons, the per-user limit, the 64-byte limit, and that the promise matches the server and the page.
- `tests/test_web.py`, `tests/web/logic.test.mjs`: endpoints, reasons, the consent line, the README note.
- `tests/test_migrations.py`: the six grants, and SQL that needs no more.
- `tests/test_deploy.py`: export, review, retention, pruning, and the CI key can't run them.
- `tests/test_deploy_compose.py` (real compose, Postgres, API image, `deploy.sh`):
  - a vote scrubbed in the database and absent from a full dump;
  - a re-vote replaces it;
  - the grant probes;
  - export, review and 180-day text removal on the real database.

## Analysis

### In-domain: the transformer verifier works
On FEVER dev the mDeBERTa verifier reaches 0.837 macro-F1 after one epoch on
20k pairs, against 0.57–0.58 for TF-IDF. TF-IDF gains almost nothing from the
evidence (claim-only 0.578 vs claim+evidence 0.573 F1). A bag of words only
sees which words occur, not whether the evidence agrees with the claim. The
claim-only score is still far above chance, which matches the known
claim-only bias in FEVER: refuted claims were written by annotators who
mutated true sentences, often with negations, so the claim alone gives the
label away (Schuster et al., 2019, "Towards Debiasing Fact Verification Models").

### Cross-dataset: the FEVER verifier says SUPPORTS to almost everything
On X-Fact the same model falls to 0.341 macro-F1 (two-way). The reason is
visible in the predicted labels: it said SUPPORTS for 2586 of 2773 test
claims (93%), although 58% of them are false (1622 REFUTES vs 1151 SUPPORTS).
Its two-way accuracy (0.421) is about what "always SUPPORTS" scores (0.415),
and below "always REFUTES" (0.585). On OOD, where 77% of claims are false,
accuracy drops to 0.256. On the all-false Hindi claims it caught almost none
(REFUTES recall 0.0 three-way, 0.027 two-way).

**Likely cause: the lexical overlap heuristic.** X-Fact evidence consists of
web search snippets retrieved with the claim as the query. Many come from
the fact-check article itself or from pages repeating the rumour, so they
**repeat the claim's words**, whether the claim is true or false. In FEVER,
high word overlap between claim and evidence usually means SUPPORTS: the
evidence is a Wikipedia sentence and true claims paraphrase it. The model
has learned the shortcut "the evidence contains my words, so it supports
me" instead of reasoning about meaning. McCoy et al. (2019), "Right for the
Wrong Reasons: Diagnosing Syntactic Heuristics in Natural Language
Inference", showed the same thing for NLI models trained on MNLI: they
predict entailment whenever the premise contains all the hypothesis words,
even when the meaning differs.

Contributing factors:
- **Evidence quality:** X-Fact snippets are not curated gold evidence. Many
  are irrelevant or only mention the topic, so the "right" answer is often
  not in the evidence at all.
- **Different kinds of false claims:** FEVER REFUTES claims are mostly
  simple mutations (negation, a swapped entity) that the evidence directly
  contradicts. Real-world misinformation is usually misleading rather than
  directly contradicted, and the snippet rarely states "this is false".
- **Language shift:** 12 of the 13 X-Fact languages are not English, and
  the model only saw English during fine-tuning.
- **NEI in 3-way:** the model also answers NEI for many claims with weak
  evidence, which is always wrong on X-Fact. That is why two-way scores are higher.

**How to test the overlap explanation (next step):** compute the fraction
of claim tokens that appear in the evidence for each X-Fact example, and
plot P(SUPPORTS) against it, separately for true and false claims. If the
heuristic is the cause, P(SUPPORTS) rises with overlap for *both* classes.

**What this means for VeriFact:** an NLI verifier trained only on FEVER is
not enough for real-world claims. Stage 2 (Hindi / translated data) and
adding real fact-check data are needed. In the pipeline, retrieving
fact-check articles, which usually state the verdict explicitly, matters
more than retrieving pages that merely repeat the claim.
