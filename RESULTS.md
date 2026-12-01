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

The earlier Stage 1 runs did not exclude the English originals of the Hindi
dev/test claims. As a result, the old zero-shot Hindi macro-F1 of **0.767**
may have been slightly inflated. The exact overlap with the historical
20K training subset has not been verified. The new matrix removes matching
originals before Stage 1 and audits every training split, so the new Hindi
and matched English-control runs are the clean comparison.

The offline matrix and resume tests use a tiny model. Production metrics
require the T4 runs and the translated Hindi splits. After each seed the
runner writes a partial `RESULTS.md` under the selected matrix profile.
When all three finish, that report supplies the mean ± sample standard
deviation and the paired Hindi-minus-control differences for this log.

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
