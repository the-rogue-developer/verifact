## Stage 3b matched continuations

Completed seeds: 42, 13, 2026.

Values are mean ± sample standard deviation. Differences are paired by seed.

### Success criteria

Fixed before the run. Mean over seeds; regressions are paired by seed against Task 1.2 Hindi.

| Criterion | Task 1.2 Hindi | Stage 3b | Matched control | Result |
|---|---:|---:|---:|---|
| FEVER dev macro-F1 ≥ start − 0.02 (Δ 0.0001 ± 0.0022) | 0.8976 ± 0.0013 | 0.8978 ± 0.0011 | 0.8939 ± 0.0027 | PASS |
| Hindi test macro-F1 ≥ start − 0.02 (Δ -0.0045 ± 0.0071) | 0.8264 ± 0.0042 | 0.8219 ± 0.0102 | 0.8381 ± 0.0085 | PASS |
| FEVER dev NEI recall ≥ 0.80 | 0.8571 ± 0.0055 | 0.8755 ± 0.0046 | 0.8181 ± 0.0072 | PASS |
| Hindi test NEI recall ≥ 0.70 (n = 142, 95% CI 0.714–0.848) | 0.7606 ± 0.0000 | 0.7911 ± 0.0285 | 0.7676 ± 0.0070 | PASS (soft) |
| test_time macro-F1 ≥ 0.90 | 0.6358 ± 0.0119 | 0.9426 ± 0.0044 | 0.6241 ± 0.0469 | PASS |
| NewsMeter holdout macro-F1 ≥ 0.90 | 0.5846 ± 0.0458 | 0.9136 ± 0.0024 | 0.5759 ± 0.0282 | PASS |
| test_time: Stage 3b beats control (Δ 0.3184 ± 0.0426) | 0.6358 ± 0.0119 | 0.9426 ± 0.0044 | 0.6241 ± 0.0469 | PASS |
| NewsMeter holdout: Stage 3b beats control (Δ 0.3376 ± 0.0262) | 0.5846 ± 0.0458 | 0.9136 ± 0.0024 | 0.5759 ± 0.0282 | PASS |

Verdict: Stage 3b meets the success criteria (the soft Hindi NEI check is reported separately).

**test_time with NEI pairs, decided three-way** (reported, not judged). The NEI pairs share few words with their claims: an overlap-only baseline trained with such pairs found 91–95% of them, so NEI recall here is not a meaningful test. NEI precision and the SUPPORTS/REFUTES recalls show whether the model calls real fact-check evidence NEI.

| Metric | Task 1.2 Hindi | Stage 3b | Matched control |
|---|---:|---:|---:|
| macro_f1 | 0.4035 ± 0.0054 | 0.6489 ± 0.0066 | 0.4493 ± 0.0083 |
| NOT ENOUGH INFO/recall | 0.9827 ± 0.0101 | 0.1033 ± 0.0151 | 0.9793 ± 0.0081 |
| NOT ENOUGH INFO/precision | 0.2034 ± 0.0032 | 0.8245 ± 0.0305 | 0.2264 ± 0.0086 |
| SUPPORTS/recall | 0.5822 ± 0.0158 | 0.9733 ± 0.0051 | 0.6740 ± 0.0613 |
| REFUTES/recall | 0.1598 ± 0.0057 | 0.9414 ± 0.0036 | 0.2098 ± 0.0278 |

### Training mix

Rows per arm: 9530 (fact-check 3965, FEVER 3336 + 800 extra FEVER NEI, Hindi 1429). Labels: {'SUPPORTS': 3160, 'NOT ENOUGH INFO': 2390, 'REFUTES': 3980}. The control replaces the fact-check share with FEVER rows {'REFUTES': 2383, 'SUPPORTS': 1582}.

| Label | n | Mean overlap | Deciles (10th…90th) |
|---|---:|---:|---|
| SUPPORTS | 3160 | 0.687 | 0.00 0.50 0.60 0.67 0.75 0.80 0.88 1.00 1.00 |
| REFUTES | 3980 | 0.644 | 0.20 0.50 0.57 0.62 0.67 0.75 0.80 0.86 1.00 |
| NOT ENOUGH INFO | 2390 | 0.457 | 0.00 0.20 0.33 0.40 0.50 0.57 0.67 0.70 0.80 |

3-way overlap-only baseline (trained on the Stage 3b mix):

| Set | Majority | Macro-F1 | NEI recall | NEI precision |
|---|---:|---:|---:|---:|
| combined_dev | 0.552 | 0.459 | 0.254 | 0.366 |
| test_time_3way | 0.630 | 0.531 | 0.438 | 0.693 |
| test_time_nei | 1.000 | 0.609 | 0.438 | 1.000 |

### X-Fact primary metrics (reported, not judged)

| Evaluation / variant / metric | Task 1.2 Hindi | Stage 3b | Matched control | Δ vs start | Δ vs control |
|---|---:|---:|---:|---:|---:|
| xfact_test / original / macro_f1 | 0.3578 ± 0.0023 | 0.3984 ± 0.0370 | 0.3537 ± 0.0228 | 0.0406 ± 0.0353 | 0.0447 ± 0.0146 |
| xfact_hindi / original / refutes_recall | 0.0268 ± 0.0067 | 0.1432 ± 0.0563 | 0.0246 ± 0.0205 | 0.1163 ± 0.0504 | 0.1186 ± 0.0370 |

### X-Fact: per-label recall, REFUTES rate and shuffled evidence

Gold REFUTES rate is in the header. On X-Fact Hindi (all REFUTES) SUPPORTS recall does not exist and REFUTES recall replaces macro-F1. The claim-only baseline ignores evidence, so shuffling cannot change it.

**xfact_test** (gold REFUTES rate 0.5849)

| Model | SUPPORTS recall | REFUTES recall | Predicted REFUTES rate | macro_f1 real | macro_f1 shuffled |
|---|---:|---:|---:|---:|---:|
| Claim-only | 0.1685 | 0.7756 | 0.7988 | 0.4414 | same (ignores evidence) |
| Overlap-only | 0.8801 | 0.1572 | 0.1417 | 0.4134 | 0.3767 |
| Task 1.2 Hindi | 0.9227 ± 0.0144 | 0.0808 ± 0.0059 | 0.0793 ± 0.0093 | 0.3578 ± 0.0023 | 0.5213 ± 0.0025 |
| Stage 3b | 0.9137 ± 0.0337 | 0.1299 ± 0.0543 | 0.1118 ± 0.0457 | 0.3984 ± 0.0370 | 0.5419 ± 0.0060 |
| Matched control | 0.9276 ± 0.0409 | 0.0762 ± 0.0356 | 0.0746 ± 0.0378 | 0.3537 ± 0.0228 | 0.5214 ± 0.0028 |

**xfact_ood** (gold REFUTES rate 0.7709)

| Model | SUPPORTS recall | REFUTES recall | Predicted REFUTES rate | macro_f1 real | macro_f1 shuffled |
|---|---:|---:|---:|---:|---:|
| Claim-only | 0.1429 | 0.8808 | 0.8753 | 0.5050 | same (ignores evidence) |
| Overlap-only | 0.8480 | 0.1048 | 0.1156 | 0.2656 | 0.4431 |
| Task 1.2 Hindi | 0.9696 ± 0.0053 | 0.0596 ± 0.0033 | 0.0529 ± 0.0014 | 0.2447 ± 0.0042 | 0.5218 ± 0.0134 |
| Stage 3b | 0.9666 ± 0.0213 | 0.0964 ± 0.0415 | 0.0819 ± 0.0369 | 0.2792 ± 0.0355 | 0.5232 ± 0.0049 |
| Matched control | 0.9737 ± 0.0123 | 0.0542 ± 0.0226 | 0.0478 ± 0.0195 | 0.2396 ± 0.0214 | 0.5045 ± 0.0220 |

**xfact_hindi** (gold REFUTES rate 1.0000)

| Model | SUPPORTS recall | REFUTES recall | Predicted REFUTES rate | refutes_recall real | refutes_recall shuffled |
|---|---:|---:|---:|---:|---:|
| Claim-only | n/a | 0.7450 | 0.7450 | 0.7450 | same (ignores evidence) |
| Overlap-only | n/a | 0.0604 | 0.0604 | 0.0604 | 1.0000 |
| Task 1.2 Hindi | n/a | 0.0268 ± 0.0067 | 0.0268 ± 0.0067 | 0.0268 ± 0.0067 | 0.6868 ± 0.0911 |
| Stage 3b | n/a | 0.1432 ± 0.0563 | 0.1432 ± 0.0563 | 0.1432 ± 0.0563 | 0.9083 ± 0.0338 |
| Matched control | n/a | 0.0246 ± 0.0205 | 0.0246 ± 0.0205 | 0.0246 ± 0.0205 | 0.6488 ± 0.1136 |

### Is the X-Fact gain real?

Stage 3b vs Task 1.2 Hindi, paired by seed. PASS needs: REFUTES recall up; SUPPORTS recall down by at most 0.05; Stage 3b macro-F1 with shuffled evidence at least 0.05 below real evidence. X-Fact Hindi has no SUPPORTS and its shuffled evidence still comes from debunks, so its gain counts as real only if X-Fact test passes all three checks.

| Check | xfact_test | xfact_ood | xfact_hindi |
|---|---:|---:|---:|
| REFUTES recall up | PASS (0.0491 ± 0.0484) | PASS (0.0367 ± 0.0403) | PASS (0.1163 ± 0.0504) |
| SUPPORTS recall not collapsing | PASS (-0.0090 ± 0.0201) | PASS (-0.0030 ± 0.0219) | n/a (no SUPPORTS) |
| Shuffled evidence clearly worse | FAIL (-0.1435 ± 0.0371) | FAIL (-0.2440 ± 0.0322) | reported above, not judged |
| REFUTES recall vs claim-only baseline (context, not judged) | -0.6457 ± 0.0543 | -0.7844 ± 0.0415 | -0.6018 ± 0.0563 |

Verdict: xfact_test gain NOT shown to be real; xfact_ood gain NOT shown to be real; xfact_hindi gain NOT shown to be real.

### Gain over text-only baselines

Both baselines are trained on the fact-check train split. The claim-only model never sees evidence; the overlap-only model sees only how many words claim and evidence share. On X-Fact Hindi (all REFUTES) accuracy is REFUTES recall.

| Evaluation / metric | Majority | Claim-only | Overlap-only | Task 1.2 Hindi | Stage 3b | Stage 3b − claim-only | Stage 3b − overlap-only |
|---|---:|---:|---:|---:|---:|---:|---:|
| xfact_test / accuracy | 0.5849 | 0.5236 | 0.4573 | 0.4302 ± 0.0029 | 0.4552 ± 0.0178 | -0.0684 ± 0.0178 | -0.0020 ± 0.0178 |
| xfact_test / macro_f1 |  | 0.4414 | 0.4134 | 0.3578 ± 0.0023 | 0.3984 ± 0.0370 | -0.0430 ± 0.0370 | -0.0151 ± 0.0370 |
| xfact_ood / accuracy | 0.7709 | 0.7117 | 0.2751 | 0.2681 ± 0.0037 | 0.2957 ± 0.0272 | -0.4160 ± 0.0272 | 0.0207 ± 0.0272 |
| xfact_ood / macro_f1 |  | 0.5050 | 0.2656 | 0.2447 ± 0.0042 | 0.2792 ± 0.0355 | -0.2257 ± 0.0355 | 0.0136 ± 0.0355 |
| xfact_hindi / accuracy | 1.0000 | 0.7450 | 0.0604 | 0.0268 ± 0.0067 | 0.1432 ± 0.0563 | -0.6018 ± 0.0563 | 0.0828 ± 0.0563 |
| test_time / accuracy | 0.7291 | 0.8013 | 0.7304 | 0.6533 ± 0.0135 | 0.9530 ± 0.0037 | 0.1517 ± 0.0037 | 0.2226 ± 0.0037 |
| test_time / macro_f1 |  | 0.7781 | 0.5510 | 0.6358 ± 0.0119 | 0.9426 ± 0.0044 | 0.1645 ± 0.0044 | 0.3916 ± 0.0044 |
| test_publisher / accuracy | 0.8209 | 0.7616 | 0.8035 | 0.6566 ± 0.0564 | 0.9456 ± 0.0018 | 0.1839 ± 0.0018 | 0.1420 ± 0.0018 |
| test_publisher / macro_f1 |  | 0.6833 | 0.5003 | 0.5846 ± 0.0458 | 0.9136 ± 0.0024 | 0.2302 ± 0.0024 | 0.4132 ± 0.0024 |

### All metrics

| Evaluation / variant / metric | Task 1.2 Hindi | Stage 3b | Matched control | Δ vs start | Δ vs control |
|---|---:|---:|---:|---:|---:|
| fever_dev / original / accuracy | 0.8967 ± 0.0014 | 0.8967 ± 0.0012 | 0.8928 ± 0.0027 | 0.0000 ± 0.0024 | 0.0039 ± 0.0037 |
| fever_dev / original / macro_f1 | 0.8976 ± 0.0013 | 0.8978 ± 0.0011 | 0.8939 ± 0.0027 | 0.0001 ± 0.0022 | 0.0039 ± 0.0037 |
| fever_dev / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| fever_dev / original / SUPPORTS/precision | 0.8797 ± 0.0030 | 0.8958 ± 0.0033 | 0.8843 ± 0.0055 | 0.0161 ± 0.0061 | 0.0115 ± 0.0040 |
| fever_dev / original / SUPPORTS/recall | 0.9557 ± 0.0020 | 0.9390 ± 0.0059 | 0.9510 ± 0.0030 | -0.0167 ± 0.0067 | -0.0120 ± 0.0029 |
| fever_dev / original / REFUTES/precision | 0.8969 ± 0.0045 | 0.9006 ± 0.0031 | 0.8554 ± 0.0035 | 0.0037 ± 0.0076 | 0.0452 ± 0.0050 |
| fever_dev / original / REFUTES/recall | 0.8895 ± 0.0070 | 0.8828 ± 0.0023 | 0.9288 ± 0.0024 | -0.0067 ± 0.0072 | -0.0460 ± 0.0008 |
| fever_dev / original / NOT ENOUGH INFO/precision | 0.9119 ± 0.0066 | 0.8944 ± 0.0037 | 0.9394 ± 0.0020 | -0.0176 ± 0.0102 | -0.0451 ± 0.0025 |
| fever_dev / original / NOT ENOUGH INFO/recall | 0.8571 ± 0.0055 | 0.8755 ± 0.0046 | 0.8181 ± 0.0072 | 0.0185 ± 0.0101 | 0.0574 ± 0.0081 |
| fever_dev / original / NOT ENOUGH INFO/support | 3848.0000 ± 0.0000 | 3848.0000 ± 0.0000 | 3848.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| fever_dev / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| hindi_test / original / accuracy | 0.8287 ± 0.0038 | 0.8246 ± 0.0100 | 0.8404 ± 0.0088 | -0.0042 ± 0.0081 | -0.0159 ± 0.0159 |
| hindi_test / original / macro_f1 | 0.8264 ± 0.0042 | 0.8219 ± 0.0102 | 0.8381 ± 0.0085 | -0.0045 ± 0.0071 | -0.0162 ± 0.0156 |
| hindi_test / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| hindi_test / original / SUPPORTS/precision | 0.8470 ± 0.0177 | 0.8618 ± 0.0124 | 0.8479 ± 0.0115 | 0.0148 ± 0.0254 | 0.0138 ± 0.0114 |
| hindi_test / original / SUPPORTS/recall | 0.9031 ± 0.0217 | 0.8983 ± 0.0148 | 0.9220 ± 0.0309 | -0.0047 ± 0.0178 | -0.0236 ± 0.0287 |
| hindi_test / original / REFUTES/precision | 0.7813 ± 0.0118 | 0.8037 ± 0.0098 | 0.8055 ± 0.0234 | 0.0224 ± 0.0137 | -0.0017 ± 0.0332 |
| hindi_test / original / REFUTES/recall | 0.8218 ± 0.0277 | 0.7759 ± 0.0228 | 0.8305 ± 0.0100 | -0.0460 ± 0.0263 | -0.0546 ± 0.0132 |
| hindi_test / original / NOT ENOUGH INFO/precision | 0.8528 ± 0.0139 | 0.8026 ± 0.0155 | 0.8652 ± 0.0111 | -0.0501 ± 0.0237 | -0.0626 ± 0.0266 |
| hindi_test / original / NOT ENOUGH INFO/recall | 0.7606 ± 0.0000 | 0.7911 ± 0.0285 | 0.7676 ± 0.0070 | 0.0305 ± 0.0285 | 0.0235 ± 0.0267 |
| hindi_test / original / NOT ENOUGH INFO/support | 142.0000 ± 0.0000 | 142.0000 ± 0.0000 | 142.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| hindi_test / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / accuracy | 0.4302 ± 0.0029 | 0.4552 ± 0.0178 | 0.4296 ± 0.0039 | 0.0250 ± 0.0203 | 0.0256 ± 0.0140 |
| xfact_test / original / macro_f1 | 0.3578 ± 0.0023 | 0.3984 ± 0.0370 | 0.3537 ± 0.0228 | 0.0406 ± 0.0353 | 0.0447 ± 0.0146 |
| xfact_test / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / SUPPORTS/precision | 0.4160 ± 0.0023 | 0.4272 ± 0.0064 | 0.4160 ± 0.0014 | 0.0112 ± 0.0086 | 0.0112 ± 0.0078 |
| xfact_test / original / SUPPORTS/recall | 0.9227 ± 0.0144 | 0.9137 ± 0.0337 | 0.9276 ± 0.0409 | -0.0090 ± 0.0201 | -0.0139 ± 0.0091 |
| xfact_test / original / REFUTES/precision | 0.5976 ± 0.0290 | 0.6778 ± 0.0083 | 0.6065 ± 0.0284 | 0.0802 ± 0.0373 | 0.0713 ± 0.0365 |
| xfact_test / original / REFUTES/recall | 0.0808 ± 0.0059 | 0.1299 ± 0.0543 | 0.0762 ± 0.0356 | 0.0491 ± 0.0484 | 0.0536 ± 0.0193 |
| xfact_test / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / predicted_refutes_rate | 0.0793 ± 0.0093 | 0.1118 ± 0.0457 | 0.0746 ± 0.0378 | 0.0325 ± 0.0365 | 0.0371 ± 0.0094 |
| xfact_test / original / gold_refutes_rate | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / overlap_high/n | 2552.0000 ± 0.0000 | 2552.0000 ± 0.0000 | 2552.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / overlap_high/accuracy | 0.4344 ± 0.0037 | 0.4578 ± 0.0178 | 0.4350 ± 0.0042 | 0.0234 ± 0.0178 | 0.0229 ± 0.0136 |
| xfact_test / original / overlap_high/REFUTES/recall | 0.0644 ± 0.0112 | 0.1124 ± 0.0556 | 0.0621 ± 0.0362 | 0.0480 ± 0.0453 | 0.0503 ± 0.0203 |
| xfact_test / original / overlap_high/SUPPORTS/recall | 0.9331 ± 0.0134 | 0.9233 ± 0.0330 | 0.9374 ± 0.0388 | -0.0098 ± 0.0202 | -0.0141 ± 0.0077 |
| xfact_test / original / overlap_low/n | 64.0000 ± 0.0000 | 64.0000 ± 0.0000 | 64.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / overlap_low/accuracy | 0.4115 ± 0.0631 | 0.5729 ± 0.0651 | 0.3750 ± 0.0156 | 0.1615 ± 0.0861 | 0.1979 ± 0.0705 |
| xfact_test / original / overlap_low/REFUTES/recall | 0.3116 ± 0.0763 | 0.4928 ± 0.0879 | 0.2536 ± 0.0453 | 0.1812 ± 0.1116 | 0.2391 ± 0.0652 |
| xfact_test / original / overlap_low/SUPPORTS/recall | 0.6667 ± 0.0556 | 0.7778 ± 0.0556 | 0.6852 ± 0.0849 | 0.1111 ± 0.0556 | 0.0926 ± 0.0849 |
| xfact_test / original / overlap_mid/n | 157.0000 ± 0.0000 | 157.0000 ± 0.0000 | 157.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / overlap_mid/accuracy | 0.3694 ± 0.0292 | 0.3652 ± 0.0133 | 0.3652 ± 0.0097 | -0.0042 ± 0.0368 | 0.0000 ± 0.0169 |
| xfact_test / original / overlap_mid/REFUTES/recall | 0.2012 ± 0.0406 | 0.2102 ± 0.0426 | 0.1892 ± 0.0312 | 0.0090 ± 0.0631 | 0.0210 ± 0.0138 |
| xfact_test / original / overlap_mid/SUPPORTS/recall | 0.7754 ± 0.0251 | 0.7391 ± 0.0575 | 0.7899 ± 0.0763 | -0.0362 ± 0.0332 | -0.0507 ± 0.0251 |
| xfact_test / masked_verdicts / accuracy | 0.4295 ± 0.0025 | 0.4549 ± 0.0188 | 0.4294 ± 0.0041 | 0.0254 ± 0.0209 | 0.0255 ± 0.0147 |
| xfact_test / masked_verdicts / macro_f1 | 0.3570 ± 0.0023 | 0.3981 ± 0.0384 | 0.3537 ± 0.0230 | 0.0411 ± 0.0363 | 0.0444 ± 0.0156 |
| xfact_test / masked_verdicts / macro_f1_drop | 0.0008 ± 0.0005 | 0.0003 ± 0.0014 | 0.0000 ± 0.0003 | -0.0005 ± 0.0011 | 0.0003 ± 0.0011 |
| xfact_test / masked_verdicts / SUPPORTS/precision | 0.4156 ± 0.0022 | 0.4270 ± 0.0069 | 0.4159 ± 0.0013 | 0.0114 ± 0.0089 | 0.0111 ± 0.0081 |
| xfact_test / masked_verdicts / SUPPORTS/recall | 0.9218 ± 0.0139 | 0.9128 ± 0.0337 | 0.9267 ± 0.0409 | -0.0090 ± 0.0208 | -0.0139 ± 0.0091 |
| xfact_test / masked_verdicts / REFUTES/precision | 0.5929 ± 0.0266 | 0.6746 ± 0.0115 | 0.6034 ± 0.0259 | 0.0818 ± 0.0381 | 0.0712 ± 0.0374 |
| xfact_test / masked_verdicts / REFUTES/recall | 0.0801 ± 0.0061 | 0.1299 ± 0.0559 | 0.0764 ± 0.0359 | 0.0497 ± 0.0499 | 0.0534 ± 0.0205 |
| xfact_test / masked_verdicts / changed_evidence_rows | 164.0000 ± 0.0000 | 164.0000 ± 0.0000 | 164.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / masked_verdicts / predicted_refutes_rate | 0.0793 ± 0.0092 | 0.1122 ± 0.0467 | 0.0751 ± 0.0380 | 0.0328 ± 0.0376 | 0.0370 ± 0.0100 |
| xfact_test / masked_verdicts / gold_refutes_rate | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / shuffled_evidence / accuracy | 0.5450 ± 0.0071 | 0.5725 ± 0.0078 | 0.5397 ± 0.0191 | 0.0275 ± 0.0092 | 0.0328 ± 0.0135 |
| xfact_test / shuffled_evidence / macro_f1 | 0.5213 ± 0.0025 | 0.5419 ± 0.0060 | 0.5214 ± 0.0028 | 0.0206 ± 0.0041 | 0.0205 ± 0.0063 |
| xfact_test / shuffled_evidence / macro_f1_drop | -0.1635 ± 0.0030 | -0.1435 ± 0.0371 | -0.1677 ± 0.0200 | 0.0199 ± 0.0340 | 0.0241 ± 0.0171 |
| xfact_test / shuffled_evidence / SUPPORTS/precision | 0.4455 ± 0.0044 | 0.4822 ± 0.0083 | 0.4467 ± 0.0099 | 0.0366 ± 0.0095 | 0.0354 ± 0.0094 |
| xfact_test / shuffled_evidence / SUPPORTS/recall | 0.3910 ± 0.0372 | 0.3834 ± 0.0567 | 0.4431 ± 0.1165 | -0.0075 ± 0.0389 | -0.0597 ± 0.0790 |
| xfact_test / shuffled_evidence / REFUTES/precision | 0.6023 ± 0.0015 | 0.6179 ± 0.0042 | 0.6069 ± 0.0068 | 0.0156 ± 0.0031 | 0.0109 ± 0.0034 |
| xfact_test / shuffled_evidence / REFUTES/recall | 0.6543 ± 0.0381 | 0.7067 ± 0.0532 | 0.6083 ± 0.1147 | 0.0524 ± 0.0424 | 0.0984 ± 0.0790 |
| xfact_test / shuffled_evidence / changed_evidence_rows | 2773.0000 ± 0.0000 | 2773.0000 ± 0.0000 | 2773.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / shuffled_evidence / predicted_refutes_rate | 0.6355 ± 0.0377 | 0.6693 ± 0.0546 | 0.5870 ± 0.1153 | 0.0338 ± 0.0408 | 0.0823 ± 0.0790 |
| xfact_test / shuffled_evidence / gold_refutes_rate | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / accuracy | 0.2681 ± 0.0037 | 0.2957 ± 0.0272 | 0.2649 ± 0.0156 | 0.0276 ± 0.0261 | 0.0309 ± 0.0126 |
| xfact_ood / original / macro_f1 | 0.2447 ± 0.0042 | 0.2792 ± 0.0355 | 0.2396 ± 0.0214 | 0.0346 ± 0.0343 | 0.0396 ± 0.0152 |
| xfact_ood / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / SUPPORTS/precision | 0.2346 ± 0.0016 | 0.2413 ± 0.0045 | 0.2343 ± 0.0032 | 0.0068 ± 0.0042 | 0.0070 ± 0.0024 |
| xfact_ood / original / SUPPORTS/recall | 0.9696 ± 0.0053 | 0.9666 ± 0.0213 | 0.9737 ± 0.0123 | -0.0030 ± 0.0219 | -0.0071 ± 0.0123 |
| xfact_ood / original / REFUTES/precision | 0.8680 ± 0.0262 | 0.9129 ± 0.0253 | 0.8745 ± 0.0437 | 0.0448 ± 0.0285 | 0.0384 ± 0.0338 |
| xfact_ood / original / REFUTES/recall | 0.0596 ± 0.0033 | 0.0964 ± 0.0415 | 0.0542 ± 0.0226 | 0.0367 ± 0.0403 | 0.0422 ± 0.0194 |
| xfact_ood / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / predicted_refutes_rate | 0.0529 ± 0.0014 | 0.0819 ± 0.0369 | 0.0478 ± 0.0195 | 0.0290 ± 0.0360 | 0.0341 ± 0.0175 |
| xfact_ood / original / gold_refutes_rate | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / overlap_high/n | 1361.0000 ± 0.0000 | 1361.0000 ± 0.0000 | 1361.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / overlap_high/accuracy | 0.2601 ± 0.0034 | 0.2861 ± 0.0288 | 0.2567 ± 0.0152 | 0.0260 ± 0.0262 | 0.0294 ± 0.0143 |
| xfact_ood / original / overlap_high/REFUTES/recall | 0.0510 ± 0.0036 | 0.0848 ± 0.0428 | 0.0456 ± 0.0221 | 0.0339 ± 0.0397 | 0.0393 ± 0.0209 |
| xfact_ood / original / overlap_high/SUPPORTS/recall | 0.9751 ± 0.0037 | 0.9740 ± 0.0195 | 0.9784 ± 0.0131 | -0.0011 ± 0.0198 | -0.0043 ± 0.0104 |
| xfact_ood / original / overlap_low/n | 19.0000 ± 0.0000 | 19.0000 ± 0.0000 | 19.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / overlap_low/accuracy | 0.5614 ± 0.1096 | 0.5263 ± 0.0000 | 0.5088 ± 0.0804 | -0.0351 ± 0.1096 | 0.0175 ± 0.0804 |
| xfact_ood / original / overlap_low/REFUTES/recall | 0.4444 ± 0.1388 | 0.4000 ± 0.0000 | 0.3778 ± 0.1018 | -0.0444 ± 0.1388 | 0.0222 ± 0.1018 |
| xfact_ood / original / overlap_low/SUPPORTS/recall | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / overlap_mid/n | 56.0000 ± 0.0000 | 56.0000 ± 0.0000 | 56.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / overlap_mid/accuracy | 0.3631 ± 0.0103 | 0.4524 ± 0.0103 | 0.3810 ± 0.0372 | 0.0893 ± 0.0179 | 0.0714 ± 0.0357 |
| xfact_ood / original / overlap_mid/REFUTES/recall | 0.1453 ± 0.0148 | 0.2906 ± 0.0296 | 0.1624 ± 0.0534 | 0.1453 ± 0.0392 | 0.1282 ± 0.0256 |
| xfact_ood / original / overlap_mid/SUPPORTS/recall | 0.8627 ± 0.0340 | 0.8235 ± 0.0588 | 0.8824 ± 0.0000 | -0.0392 ± 0.0679 | -0.0588 ± 0.0588 |
| xfact_ood / masked_verdicts / accuracy | 0.2686 ± 0.0036 | 0.2955 ± 0.0273 | 0.2642 ± 0.0156 | 0.0269 ± 0.0258 | 0.0313 ± 0.0126 |
| xfact_ood / masked_verdicts / macro_f1 | 0.2454 ± 0.0038 | 0.2791 ± 0.0355 | 0.2389 ± 0.0215 | 0.0337 ± 0.0338 | 0.0402 ± 0.0148 |
| xfact_ood / masked_verdicts / macro_f1_drop | -0.0007 ± 0.0007 | 0.0001 ± 0.0007 | 0.0007 ± 0.0002 | 0.0008 ± 0.0013 | -0.0006 ± 0.0009 |
| xfact_ood / masked_verdicts / SUPPORTS/precision | 0.2345 ± 0.0018 | 0.2410 ± 0.0045 | 0.2339 ± 0.0032 | 0.0065 ± 0.0041 | 0.0071 ± 0.0027 |
| xfact_ood / masked_verdicts / SUPPORTS/recall | 0.9686 ± 0.0070 | 0.9645 ± 0.0213 | 0.9716 ± 0.0140 | -0.0041 ± 0.0230 | -0.0071 ± 0.0127 |
| xfact_ood / masked_verdicts / REFUTES/precision | 0.8663 ± 0.0305 | 0.9069 ± 0.0200 | 0.8665 ± 0.0487 | 0.0406 ± 0.0316 | 0.0404 ± 0.0403 |
| xfact_ood / masked_verdicts / REFUTES/recall | 0.0605 ± 0.0027 | 0.0967 ± 0.0417 | 0.0539 ± 0.0229 | 0.0361 ± 0.0400 | 0.0428 ± 0.0190 |
| xfact_ood / masked_verdicts / changed_evidence_rows | 117.0000 ± 0.0000 | 117.0000 ± 0.0000 | 117.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / masked_verdicts / predicted_refutes_rate | 0.0539 ± 0.0011 | 0.0826 ± 0.0370 | 0.0481 ± 0.0201 | 0.0288 ± 0.0360 | 0.0346 ± 0.0169 |
| xfact_ood / masked_verdicts / gold_refutes_rate | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / shuffled_evidence / accuracy | 0.6209 ± 0.0122 | 0.6794 ± 0.0185 | 0.5799 ± 0.0572 | 0.0585 ± 0.0219 | 0.0996 ± 0.0389 |
| xfact_ood / shuffled_evidence / macro_f1 | 0.5218 ± 0.0134 | 0.5232 ± 0.0049 | 0.5045 ± 0.0220 | 0.0013 ± 0.0162 | 0.0187 ± 0.0182 |
| xfact_ood / shuffled_evidence / macro_f1_drop | -0.2772 ± 0.0093 | -0.2440 ± 0.0322 | -0.2649 ± 0.0075 | 0.0332 ± 0.0367 | 0.0210 ± 0.0331 |
| xfact_ood / shuffled_evidence / SUPPORTS/precision | 0.2625 ± 0.0203 | 0.2711 ± 0.0131 | 0.2549 ± 0.0144 | 0.0086 ± 0.0281 | 0.0162 ± 0.0202 |
| xfact_ood / shuffled_evidence / SUPPORTS/recall | 0.3678 ± 0.0846 | 0.2340 ± 0.0211 | 0.4347 ± 0.1329 | -0.1337 ± 0.0840 | -0.2006 ± 0.1125 |
| xfact_ood / shuffled_evidence / REFUTES/precision | 0.7881 ± 0.0124 | 0.7810 ± 0.0017 | 0.7888 ± 0.0118 | -0.0071 ± 0.0130 | -0.0079 ± 0.0133 |
| xfact_ood / shuffled_evidence / REFUTES/recall | 0.6962 ± 0.0408 | 0.8118 ± 0.0303 | 0.6230 ± 0.1125 | 0.1156 ± 0.0478 | 0.1888 ± 0.0822 |
| xfact_ood / shuffled_evidence / changed_evidence_rows | 1436.0000 ± 0.0000 | 1436.0000 ± 0.0000 | 1436.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / shuffled_evidence / predicted_refutes_rate | 0.6815 ± 0.0508 | 0.8013 ± 0.0282 | 0.6098 ± 0.1167 | 0.1198 ± 0.0546 | 0.1915 ± 0.0886 |
| xfact_ood / shuffled_evidence / gold_refutes_rate | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / refutes_recall | 0.0268 ± 0.0067 | 0.1432 ± 0.0563 | 0.0246 ± 0.0205 | 0.1163 ± 0.0504 | 0.1186 ± 0.0370 |
| xfact_hindi / original / refutes_caught | 4.0000 ± 1.0000 | 21.3333 ± 8.3865 | 3.6667 ± 3.0551 | 17.3333 ± 7.5056 | 17.6667 ± 5.5076 |
| xfact_hindi / original / refutes_recall_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / predicted_refutes_rate | 0.0268 ± 0.0067 | 0.1432 ± 0.0563 | 0.0246 ± 0.0205 | 0.1163 ± 0.0504 | 0.1186 ± 0.0370 |
| xfact_hindi / original / gold_refutes_rate | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / overlap_high/n | 144.0000 ± 0.0000 | 144.0000 ± 0.0000 | 144.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / overlap_high/accuracy | 0.0231 ± 0.0106 | 0.1227 ± 0.0561 | 0.0208 ± 0.0184 | 0.0995 ± 0.0462 | 0.1019 ± 0.0382 |
| xfact_hindi / original / overlap_high/REFUTES/recall | 0.0231 ± 0.0106 | 0.1227 ± 0.0561 | 0.0208 ± 0.0184 | 0.0995 ± 0.0462 | 0.1019 ± 0.0382 |
| xfact_hindi / original / overlap_low/n | 4.0000 ± 0.0000 | 4.0000 ± 0.0000 | 4.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / overlap_low/accuracy | 0.1667 ± 0.2887 | 0.9167 ± 0.1443 | 0.1667 ± 0.1443 | 0.7500 ± 0.2500 | 0.7500 ± 0.0000 |
| xfact_hindi / original / overlap_low/REFUTES/recall | 0.1667 ± 0.2887 | 0.9167 ± 0.1443 | 0.1667 ± 0.1443 | 0.7500 ± 0.2500 | 0.7500 ± 0.0000 |
| xfact_hindi / original / overlap_mid/n | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / overlap_mid/accuracy | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / overlap_mid/REFUTES/recall | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / masked_verdicts / refutes_recall | 0.0291 ± 0.0077 | 0.1566 ± 0.0686 | 0.0246 ± 0.0205 | 0.1275 ± 0.0640 | 0.1320 ± 0.0486 |
| xfact_hindi / masked_verdicts / refutes_caught | 4.3333 ± 1.1547 | 23.3333 ± 10.2144 | 3.6667 ± 3.0551 | 19.0000 ± 9.5394 | 19.6667 ± 7.2342 |
| xfact_hindi / masked_verdicts / refutes_recall_drop | -0.0022 ± 0.0039 | -0.0134 ± 0.0134 | 0.0000 ± 0.0000 | -0.0112 ± 0.0140 | -0.0134 ± 0.0134 |
| xfact_hindi / masked_verdicts / changed_evidence_rows | 58.0000 ± 0.0000 | 58.0000 ± 0.0000 | 58.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / masked_verdicts / predicted_refutes_rate | 0.0291 ± 0.0077 | 0.1566 ± 0.0686 | 0.0246 ± 0.0205 | 0.1275 ± 0.0640 | 0.1320 ± 0.0486 |
| xfact_hindi / masked_verdicts / gold_refutes_rate | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / shuffled_evidence / refutes_recall | 0.6868 ± 0.0911 | 0.9083 ± 0.0338 | 0.6488 ± 0.1136 | 0.2215 ± 0.0681 | 0.2595 ± 0.0801 |
| xfact_hindi / shuffled_evidence / refutes_caught | 102.3333 ± 13.5769 | 135.3333 ± 5.0332 | 96.6667 ± 16.9214 | 33.0000 ± 10.1489 | 38.6667 ± 11.9304 |
| xfact_hindi / shuffled_evidence / refutes_recall_drop | -0.6600 ± 0.0916 | -0.7651 ± 0.0604 | -0.6242 ± 0.1042 | -0.1051 ± 0.0437 | -0.1409 ± 0.0940 |
| xfact_hindi / shuffled_evidence / changed_evidence_rows | 149.0000 ± 0.0000 | 149.0000 ± 0.0000 | 149.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / shuffled_evidence / predicted_refutes_rate | 0.6868 ± 0.0911 | 0.9083 ± 0.0338 | 0.6488 ± 0.1136 | 0.2215 ± 0.0681 | 0.2595 ± 0.0801 |
| xfact_hindi / shuffled_evidence / gold_refutes_rate | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / accuracy | 0.6533 ± 0.0135 | 0.9530 ± 0.0037 | 0.6366 ± 0.0566 | 0.2996 ± 0.0169 | 0.3163 ± 0.0531 |
| test_time / original / macro_f1 | 0.6358 ± 0.0119 | 0.9426 ± 0.0044 | 0.6241 ± 0.0469 | 0.3067 ± 0.0159 | 0.3184 ± 0.0426 |
| test_time / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / SUPPORTS/precision | 0.4259 ± 0.0113 | 0.8686 ± 0.0075 | 0.4204 ± 0.0432 | 0.4427 ± 0.0183 | 0.4482 ± 0.0361 |
| test_time / original / SUPPORTS/recall | 0.8016 ± 0.0106 | 0.9736 ± 0.0047 | 0.8473 ± 0.0460 | 0.1721 ± 0.0084 | 0.1264 ± 0.0507 |
| test_time / original / REFUTES/precision | 0.8903 ± 0.0053 | 0.9897 ± 0.0018 | 0.9090 ± 0.0104 | 0.0995 ± 0.0054 | 0.0808 ± 0.0122 |
| test_time / original / REFUTES/recall | 0.5983 ± 0.0191 | 0.9453 ± 0.0034 | 0.5584 ± 0.0946 | 0.3470 ± 0.0224 | 0.3869 ± 0.0915 |
| test_time / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / predicted_refutes_rate | 0.4900 ± 0.0149 | 0.6964 ± 0.0013 | 0.4485 ± 0.0814 | 0.2064 ± 0.0161 | 0.2479 ± 0.0804 |
| test_time / original / gold_refutes_rate | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / overlap_high/n | 827.0000 ± 0.0000 | 827.0000 ± 0.0000 | 827.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / overlap_high/accuracy | 0.6239 ± 0.0231 | 0.9633 ± 0.0035 | 0.6586 ± 0.0390 | 0.3394 ± 0.0251 | 0.3047 ± 0.0358 |
| test_time / original / overlap_high/REFUTES/recall | 0.4288 ± 0.0450 | 0.9444 ± 0.0021 | 0.4573 ± 0.0867 | 0.5157 ± 0.0471 | 0.4872 ± 0.0846 |
| test_time / original / overlap_high/SUPPORTS/recall | 0.8784 ± 0.0143 | 0.9879 ± 0.0058 | 0.9211 ± 0.0237 | 0.1096 ± 0.0085 | 0.0669 ± 0.0291 |
| test_time / original / overlap_low/n | 902.0000 ± 0.0000 | 902.0000 ± 0.0000 | 902.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / overlap_low/accuracy | 0.6948 ± 0.0050 | 0.9479 ± 0.0062 | 0.6197 ± 0.1193 | 0.2531 ± 0.0094 | 0.3282 ± 0.1137 |
| test_time / original / overlap_low/REFUTES/recall | 0.6948 ± 0.0050 | 0.9479 ± 0.0062 | 0.6197 ± 0.1193 | 0.2531 ± 0.0094 | 0.3282 ± 0.1137 |
| test_time / original / overlap_mid/n | 1446.0000 ± 0.0000 | 1446.0000 ± 0.0000 | 1446.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / overlap_mid/accuracy | 0.6443 ± 0.0147 | 0.9502 ± 0.0048 | 0.6346 ± 0.0314 | 0.3059 ± 0.0190 | 0.3156 ± 0.0288 |
| test_time / original / overlap_mid/REFUTES/recall | 0.5901 ± 0.0218 | 0.9432 ± 0.0058 | 0.5499 ± 0.0810 | 0.3531 ± 0.0254 | 0.3933 ± 0.0788 |
| test_time / original / overlap_mid/SUPPORTS/recall | 0.7465 ± 0.0111 | 0.9634 ± 0.0042 | 0.7944 ± 0.0622 | 0.2169 ± 0.0122 | 0.1690 ± 0.0663 |
| test_time / masked_verdicts / accuracy | 0.6492 ± 0.0120 | 0.9447 ± 0.0032 | 0.6369 ± 0.0543 | 0.2954 ± 0.0147 | 0.3078 ± 0.0511 |
| test_time / masked_verdicts / macro_f1 | 0.6317 ± 0.0104 | 0.9329 ± 0.0039 | 0.6242 ± 0.0452 | 0.3012 ± 0.0135 | 0.3087 ± 0.0414 |
| test_time / masked_verdicts / macro_f1_drop | 0.0041 ± 0.0016 | 0.0097 ± 0.0011 | -0.0000 ± 0.0017 | 0.0055 ± 0.0026 | 0.0097 ± 0.0016 |
| test_time / masked_verdicts / SUPPORTS/precision | 0.4220 ± 0.0097 | 0.8476 ± 0.0046 | 0.4198 ± 0.0416 | 0.4256 ± 0.0137 | 0.4278 ± 0.0370 |
| test_time / masked_verdicts / SUPPORTS/recall | 0.7957 ± 0.0119 | 0.9702 ± 0.0068 | 0.8434 ± 0.0396 | 0.1744 ± 0.0073 | 0.1267 ± 0.0463 |
| test_time / masked_verdicts / REFUTES/precision | 0.8869 ± 0.0052 | 0.9883 ± 0.0027 | 0.9067 ± 0.0075 | 0.1014 ± 0.0047 | 0.0815 ± 0.0101 |
| test_time / masked_verdicts / REFUTES/recall | 0.5948 ± 0.0180 | 0.9352 ± 0.0019 | 0.5601 ± 0.0891 | 0.3404 ± 0.0198 | 0.3751 ± 0.0872 |
| test_time / masked_verdicts / changed_evidence_rows | 787.0000 ± 0.0000 | 787.0000 ± 0.0000 | 787.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / masked_verdicts / predicted_refutes_rate | 0.4890 ± 0.0148 | 0.6900 ± 0.0007 | 0.4508 ± 0.0757 | 0.2009 ± 0.0145 | 0.2392 ± 0.0761 |
| test_time / masked_verdicts / gold_refutes_rate | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / shuffled_evidence / accuracy | 0.6658 ± 0.0291 | 0.8360 ± 0.0057 | 0.6239 ± 0.0790 | 0.1702 ± 0.0234 | 0.2121 ± 0.0751 |
| test_time / shuffled_evidence / macro_f1 | 0.5050 ± 0.0029 | 0.7804 ± 0.0042 | 0.5053 ± 0.0204 | 0.2754 ± 0.0013 | 0.2750 ± 0.0182 |
| test_time / shuffled_evidence / macro_f1_drop | 0.1309 ± 0.0135 | 0.1622 ± 0.0025 | 0.1188 ± 0.0447 | 0.0313 ± 0.0153 | 0.0434 ± 0.0434 |
| test_time / shuffled_evidence / SUPPORTS/precision | 0.3100 ± 0.0347 | 0.7392 ± 0.0416 | 0.3029 ± 0.0328 | 0.4292 ± 0.0138 | 0.4363 ± 0.0388 |
| test_time / shuffled_evidence / SUPPORTS/recall | 0.1795 ± 0.0390 | 0.6151 ± 0.0396 | 0.2690 ± 0.1236 | 0.4357 ± 0.0238 | 0.3461 ± 0.1314 |
| test_time / shuffled_evidence / REFUTES/precision | 0.7351 ± 0.0034 | 0.8654 ± 0.0093 | 0.7346 ± 0.0085 | 0.1303 ± 0.0114 | 0.1308 ± 0.0142 |
| test_time / shuffled_evidence / REFUTES/recall | 0.8465 ± 0.0544 | 0.9181 ± 0.0213 | 0.7558 ± 0.1541 | 0.0716 ± 0.0364 | 0.1623 ± 0.1496 |
| test_time / shuffled_evidence / changed_evidence_rows | 3175.0000 ± 0.0000 | 3175.0000 ± 0.0000 | 3175.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / shuffled_evidence / predicted_refutes_rate | 0.8395 ± 0.0502 | 0.7736 ± 0.0261 | 0.7491 ± 0.1457 | -0.0658 ± 0.0308 | 0.0246 ± 0.1438 |
| test_time / shuffled_evidence / gold_refutes_rate | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / accuracy | 0.6566 ± 0.0564 | 0.9456 ± 0.0018 | 0.6348 ± 0.0464 | 0.2890 ± 0.0556 | 0.3108 ± 0.0451 |
| test_publisher / original / macro_f1 | 0.5846 ± 0.0458 | 0.9136 ± 0.0024 | 0.5759 ± 0.0282 | 0.3289 ± 0.0446 | 0.3376 ± 0.0262 |
| test_publisher / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / SUPPORTS/precision | 0.3001 ± 0.0437 | 0.7941 ± 0.0087 | 0.2951 ± 0.0187 | 0.4940 ± 0.0417 | 0.4990 ± 0.0102 |
| test_publisher / original / SUPPORTS/recall | 0.6667 ± 0.0101 | 0.9402 ± 0.0051 | 0.7379 ± 0.0866 | 0.2735 ± 0.0134 | 0.2023 ± 0.0821 |
| test_publisher / original / REFUTES/precision | 0.8993 ± 0.0110 | 0.9864 ± 0.0011 | 0.9159 ± 0.0168 | 0.0871 ± 0.0107 | 0.0705 ± 0.0159 |
| test_publisher / original / REFUTES/recall | 0.6543 ± 0.0673 | 0.9468 ± 0.0031 | 0.6123 ± 0.0730 | 0.2924 ± 0.0670 | 0.3345 ± 0.0705 |
| test_publisher / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / predicted_refutes_rate | 0.5968 ± 0.0542 | 0.7879 ± 0.0033 | 0.5495 ± 0.0742 | 0.1910 ± 0.0544 | 0.2384 ± 0.0714 |
| test_publisher / original / gold_refutes_rate | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / overlap_high/n | 673.0000 ± 0.0000 | 673.0000 ± 0.0000 | 673.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / overlap_high/accuracy | 0.5998 ± 0.0818 | 0.9633 ± 0.0052 | 0.6048 ± 0.0180 | 0.3635 ± 0.0799 | 0.3586 ± 0.0209 |
| test_publisher / original / overlap_high/REFUTES/recall | 0.5493 ± 0.1188 | 0.9748 ± 0.0045 | 0.5284 ± 0.0372 | 0.4255 ± 0.1156 | 0.4464 ± 0.0408 |
| test_publisher / original / overlap_high/SUPPORTS/recall | 0.7111 ± 0.0137 | 0.9381 ± 0.0082 | 0.7730 ± 0.0595 | 0.2270 ± 0.0220 | 0.1651 ± 0.0550 |
| test_publisher / original / overlap_low/n | 903.0000 ± 0.0000 | 903.0000 ± 0.0000 | 903.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / overlap_low/accuracy | 0.7128 ± 0.0451 | 0.9313 ± 0.0059 | 0.6390 ± 0.1028 | 0.2185 ± 0.0433 | 0.2924 ± 0.0979 |
| test_publisher / original / overlap_low/REFUTES/recall | 0.7119 ± 0.0459 | 0.9336 ± 0.0053 | 0.6389 ± 0.1037 | 0.2217 ± 0.0441 | 0.2948 ± 0.0995 |
| test_publisher / original / overlap_low/SUPPORTS/recall | 0.9167 ± 0.1443 | 0.4167 ± 0.1443 | 0.6667 ± 0.1443 | -0.5000 ± 0.2500 | -0.2500 ± 0.2500 |
| test_publisher / original / overlap_mid/n | 1193.0000 ± 0.0000 | 1193.0000 ± 0.0000 | 1193.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / overlap_mid/accuracy | 0.6460 ± 0.0514 | 0.9464 ± 0.0022 | 0.6485 ± 0.0246 | 0.3004 ± 0.0521 | 0.2978 ± 0.0224 |
| test_publisher / original / overlap_mid/REFUTES/recall | 0.6509 ± 0.0637 | 0.9455 ± 0.0044 | 0.6286 ± 0.0629 | 0.2945 ± 0.0660 | 0.3169 ± 0.0586 |
| test_publisher / original / overlap_mid/SUPPORTS/recall | 0.6300 ± 0.0134 | 0.9492 ± 0.0054 | 0.7128 ± 0.1059 | 0.3191 ± 0.0128 | 0.2364 ± 0.1006 |
| test_publisher / masked_verdicts / accuracy | 0.6259 ± 0.0338 | 0.9287 ± 0.0008 | 0.6153 ± 0.0451 | 0.3029 ± 0.0331 | 0.3135 ± 0.0452 |
| test_publisher / masked_verdicts / macro_f1 | 0.5586 ± 0.0264 | 0.8875 ± 0.0026 | 0.5574 ± 0.0271 | 0.3288 ± 0.0241 | 0.3301 ± 0.0288 |
| test_publisher / masked_verdicts / macro_f1_drop | 0.0260 ± 0.0195 | 0.0261 ± 0.0033 | 0.0185 ± 0.0066 | 0.0001 ± 0.0210 | 0.0076 ± 0.0075 |
| test_publisher / masked_verdicts / SUPPORTS/precision | 0.2745 ± 0.0220 | 0.7505 ± 0.0091 | 0.2785 ± 0.0163 | 0.4760 ± 0.0272 | 0.4720 ± 0.0086 |
| test_publisher / masked_verdicts / SUPPORTS/recall | 0.6566 ± 0.0081 | 0.9026 ± 0.0244 | 0.7130 ± 0.0701 | 0.2460 ± 0.0304 | 0.1895 ± 0.0458 |
| test_publisher / masked_verdicts / REFUTES/precision | 0.8918 ± 0.0067 | 0.9778 ± 0.0053 | 0.9055 ± 0.0114 | 0.0860 ± 0.0062 | 0.0723 ± 0.0065 |
| test_publisher / masked_verdicts / REFUTES/recall | 0.6192 ± 0.0411 | 0.9344 ± 0.0049 | 0.5939 ± 0.0691 | 0.3153 ± 0.0443 | 0.3405 ± 0.0642 |
| test_publisher / masked_verdicts / changed_evidence_rows | 786.0000 ± 0.0000 | 786.0000 ± 0.0000 | 786.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / masked_verdicts / predicted_refutes_rate | 0.5698 ± 0.0338 | 0.7845 ± 0.0084 | 0.5389 ± 0.0687 | 0.2148 ± 0.0401 | 0.2456 ± 0.0604 |
| test_publisher / masked_verdicts / gold_refutes_rate | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / shuffled_evidence / accuracy | 0.6924 ± 0.0589 | 0.8400 ± 0.0210 | 0.6365 ± 0.1239 | 0.1476 ± 0.0403 | 0.2036 ± 0.1188 |
| test_publisher / shuffled_evidence / macro_f1 | 0.4958 ± 0.0156 | 0.7378 ± 0.0219 | 0.4772 ± 0.0285 | 0.2420 ± 0.0375 | 0.2606 ± 0.0378 |
| test_publisher / shuffled_evidence / macro_f1_drop | 0.0889 ± 0.0612 | 0.1758 ± 0.0204 | 0.0987 ± 0.0075 | 0.0869 ± 0.0816 | 0.0771 ± 0.0279 |
| test_publisher / shuffled_evidence / SUPPORTS/precision | 0.1767 ± 0.0263 | 0.5542 ± 0.0636 | 0.1742 ± 0.0204 | 0.3775 ± 0.0899 | 0.3801 ± 0.0827 |
| test_publisher / shuffled_evidence / SUPPORTS/recall | 0.2110 ± 0.1217 | 0.5988 ± 0.0088 | 0.2930 ± 0.2305 | 0.3878 ± 0.1130 | 0.3058 ± 0.2257 |
| test_publisher / shuffled_evidence / REFUTES/precision | 0.8228 ± 0.0047 | 0.9107 ± 0.0008 | 0.8233 ± 0.0080 | 0.0879 ± 0.0055 | 0.0874 ± 0.0081 |
| test_publisher / shuffled_evidence / REFUTES/recall | 0.7975 ± 0.0982 | 0.8927 ± 0.0275 | 0.7114 ± 0.2012 | 0.0952 ± 0.0729 | 0.1813 ± 0.1932 |
| test_publisher / shuffled_evidence / changed_evidence_rows | 2769.0000 ± 0.0000 | 2769.0000 ± 0.0000 | 2769.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / shuffled_evidence / predicted_refutes_rate | 0.7960 ± 0.1023 | 0.8046 ± 0.0241 | 0.7106 ± 0.2064 | 0.0087 ± 0.0797 | 0.0940 ± 0.1986 |
| test_publisher / shuffled_evidence / gold_refutes_rate | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time_3way / original / accuracy | 0.3706 ± 0.0050 | 0.8348 ± 0.0015 | 0.4231 ± 0.0046 | 0.4642 ± 0.0055 | 0.4117 ± 0.0040 |
| test_time_3way / original / macro_f1 | 0.4035 ± 0.0054 | 0.6489 ± 0.0066 | 0.4493 ± 0.0083 | 0.2454 ± 0.0033 | 0.1996 ± 0.0129 |
| test_time_3way / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time_3way / original / SUPPORTS/precision | 0.6370 ± 0.0228 | 0.7784 ± 0.0048 | 0.6228 ± 0.0506 | 0.1413 ± 0.0197 | 0.1556 ± 0.0541 |
| test_time_3way / original / SUPPORTS/recall | 0.5822 ± 0.0158 | 0.9733 ± 0.0051 | 0.6740 ± 0.0613 | 0.3911 ± 0.0136 | 0.2992 ± 0.0663 |
| test_time_3way / original / REFUTES/precision | 0.7842 ± 0.0199 | 0.8590 ± 0.0048 | 0.8514 ± 0.0183 | 0.0748 ± 0.0245 | 0.0076 ± 0.0229 |
| test_time_3way / original / REFUTES/recall | 0.1598 ± 0.0057 | 0.9414 ± 0.0036 | 0.2098 ± 0.0278 | 0.7816 ± 0.0091 | 0.7316 ± 0.0243 |
| test_time_3way / original / NOT ENOUGH INFO/precision | 0.2034 ± 0.0032 | 0.8245 ± 0.0305 | 0.2264 ± 0.0086 | 0.6211 ± 0.0335 | 0.5981 ± 0.0258 |
| test_time_3way / original / NOT ENOUGH INFO/recall | 0.9827 ± 0.0101 | 0.1033 ± 0.0151 | 0.9793 ± 0.0081 | -0.8793 ± 0.0083 | -0.8760 ± 0.0111 |
| test_time_3way / original / NOT ENOUGH INFO/support | 500.0000 ± 0.0000 | 500.0000 ± 0.0000 | 500.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time_3way / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
