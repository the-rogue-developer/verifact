## Stage 3 matched continuations

Completed seeds: 42, 13, 2026.

Values are mean ± sample standard deviation. Differences are paired by seed.

### Primary metrics

| Evaluation / variant / metric | Task 1.2 Hindi | Stage 3 | FEVER control | Δ vs Hindi | Δ vs control |
|---|---:|---:|---:|---:|---:|
| xfact_test / original / macro_f1 | 0.3578 ± 0.0023 | 0.3909 ± 0.0311 | 0.3547 ± 0.0146 | 0.0331 ± 0.0289 | 0.0361 ± 0.0173 |
| xfact_hindi / original / refutes_recall | 0.0268 ± 0.0067 | 0.1477 ± 0.0403 | 0.0336 ± 0.0232 | 0.1208 ± 0.0374 | 0.1141 ± 0.0232 |

### X-Fact: per-label recall, REFUTES rate and shuffled evidence

Gold REFUTES rate is in the header. On X-Fact Hindi (all REFUTES) SUPPORTS recall does not exist and REFUTES recall replaces macro-F1. The claim-only baseline ignores evidence, so shuffling cannot change it.

**xfact_test** (gold REFUTES rate 0.5849)

| Model | SUPPORTS recall | REFUTES recall | Predicted REFUTES rate | macro_f1 real | macro_f1 shuffled |
|---|---:|---:|---:|---:|---:|
| Claim-only | 0.1685 | 0.7756 | 0.7988 | 0.4414 | same (ignores evidence) |
| Overlap-only | 0.8801 | 0.1572 | 0.1417 | 0.4134 | 0.3767 |
| Task 1.2 Hindi | 0.9227 ± 0.0144 | 0.0808 ± 0.0059 | 0.0793 ± 0.0093 | 0.3578 ± 0.0023 | 0.5213 ± 0.0025 |
| Stage 3 | 0.9325 ± 0.0160 | 0.1145 ± 0.0399 | 0.0950 ± 0.0299 | 0.3909 ± 0.0311 | 0.5385 ± 0.0221 |
| FEVER control | 0.9305 ± 0.0199 | 0.0756 ± 0.0202 | 0.0731 ± 0.0195 | 0.3547 ± 0.0146 | 0.5325 ± 0.0290 |

**xfact_ood** (gold REFUTES rate 0.7709)

| Model | SUPPORTS recall | REFUTES recall | Predicted REFUTES rate | macro_f1 real | macro_f1 shuffled |
|---|---:|---:|---:|---:|---:|
| Claim-only | 0.1429 | 0.8808 | 0.8753 | 0.5050 | same (ignores evidence) |
| Overlap-only | 0.8480 | 0.1048 | 0.1156 | 0.2656 | 0.4431 |
| Task 1.2 Hindi | 0.9696 ± 0.0053 | 0.0596 ± 0.0033 | 0.0529 ± 0.0014 | 0.2447 ± 0.0042 | 0.5218 ± 0.0134 |
| Stage 3 | 0.9777 ± 0.0046 | 0.0903 ± 0.0305 | 0.0747 ± 0.0245 | 0.2760 ± 0.0284 | 0.5216 ± 0.0077 |
| FEVER control | 0.9706 ± 0.0046 | 0.0587 ± 0.0131 | 0.0520 ± 0.0106 | 0.2438 ± 0.0129 | 0.5201 ± 0.0056 |

**xfact_hindi** (gold REFUTES rate 1.0000)

| Model | SUPPORTS recall | REFUTES recall | Predicted REFUTES rate | refutes_recall real | refutes_recall shuffled |
|---|---:|---:|---:|---:|---:|
| Claim-only | n/a | 0.7450 | 0.7450 | 0.7450 | same (ignores evidence) |
| Overlap-only | n/a | 0.0604 | 0.0604 | 0.0604 | 1.0000 |
| Task 1.2 Hindi | n/a | 0.0268 ± 0.0067 | 0.0268 ± 0.0067 | 0.0268 ± 0.0067 | 0.6868 ± 0.0911 |
| Stage 3 | n/a | 0.1477 ± 0.0403 | 0.1477 ± 0.0403 | 0.1477 ± 0.0403 | 0.8949 ± 0.0579 |
| FEVER control | n/a | 0.0336 ± 0.0232 | 0.0336 ± 0.0232 | 0.0336 ± 0.0232 | 0.7629 ± 0.1424 |

### Is the X-Fact gain real?

Stage 3 vs Task 1.2 Hindi, paired by seed. PASS needs: REFUTES recall up; SUPPORTS recall down by at most 0.05; Stage 3 macro-F1 with shuffled evidence at least 0.05 below real evidence. X-Fact Hindi has no SUPPORTS and its shuffled evidence still comes from debunks, so its gain counts as real only if X-Fact test passes all three checks.

| Check | xfact_test | xfact_ood | xfact_hindi |
|---|---:|---:|---:|
| REFUTES recall up | PASS (0.0337 ± 0.0342) | PASS (0.0307 ± 0.0282) | PASS (0.1208 ± 0.0374) |
| SUPPORTS recall not collapsing | PASS (0.0098 ± 0.0116) | PASS (0.0081 ± 0.0076) | n/a (no SUPPORTS) |
| Shuffled evidence clearly worse | FAIL (-0.1476 ± 0.0474) | FAIL (-0.2456 ± 0.0252) | reported above, not judged |
| REFUTES recall vs claim-only baseline (context, not judged) | -0.6611 ± 0.0399 | -0.7904 ± 0.0305 | -0.5973 ± 0.0403 |

Verdict: xfact_test gain NOT shown to be real; xfact_ood gain NOT shown to be real; xfact_hindi gain NOT shown to be real.

### Gain over text-only baselines

Both baselines are trained on the fact-check train split. The claim-only model never sees evidence; the overlap-only model sees only how many words claim and evidence share. On X-Fact Hindi (all REFUTES) accuracy is REFUTES recall.

| Evaluation / metric | Majority | Claim-only | Overlap-only | Task 1.2 Hindi | Stage 3 | Stage 3 − claim-only | Stage 3 − overlap-only |
|---|---:|---:|---:|---:|---:|---:|---:|
| xfact_test / accuracy | 0.5849 | 0.5236 | 0.4573 | 0.4302 ± 0.0029 | 0.4540 ± 0.0169 | -0.0696 ± 0.0169 | -0.0032 ± 0.0169 |
| xfact_test / macro_f1 |  | 0.4414 | 0.4134 | 0.3578 ± 0.0023 | 0.3909 ± 0.0311 | -0.0505 ± 0.0311 | -0.0226 ± 0.0311 |
| xfact_ood / accuracy | 0.7709 | 0.7117 | 0.2751 | 0.2681 ± 0.0037 | 0.2936 ± 0.0226 | -0.4181 ± 0.0226 | 0.0186 ± 0.0226 |
| xfact_ood / macro_f1 |  | 0.5050 | 0.2656 | 0.2447 ± 0.0042 | 0.2760 ± 0.0284 | -0.2290 ± 0.0284 | 0.0104 ± 0.0284 |
| xfact_hindi / accuracy | 1.0000 | 0.7450 | 0.0604 | 0.0268 ± 0.0067 | 0.1477 ± 0.0403 | -0.5973 ± 0.0403 | 0.0872 ± 0.0403 |
| test_time / accuracy | 0.7291 | 0.8013 | 0.7304 | 0.6533 ± 0.0135 | 0.9570 ± 0.0032 | 0.1557 ± 0.0032 | 0.2266 ± 0.0032 |
| test_time / macro_f1 |  | 0.7781 | 0.5510 | 0.6358 ± 0.0119 | 0.9472 ± 0.0037 | 0.1691 ± 0.0037 | 0.3962 ± 0.0037 |
| test_publisher / accuracy | 0.8209 | 0.7616 | 0.8035 | 0.6566 ± 0.0564 | 0.9546 ± 0.0032 | 0.1930 ± 0.0032 | 0.1511 ± 0.0032 |
| test_publisher / macro_f1 |  | 0.6833 | 0.5003 | 0.5846 ± 0.0458 | 0.9264 ± 0.0057 | 0.2430 ± 0.0057 | 0.4260 ± 0.0057 |

### All metrics

| Evaluation / variant / metric | Task 1.2 Hindi | Stage 3 | FEVER control | Δ vs Hindi | Δ vs control |
|---|---:|---:|---:|---:|---:|
| fever_dev / original / accuracy | 0.8967 ± 0.0014 | 0.7376 ± 0.0094 | 0.7575 ± 0.0063 | -0.1592 ± 0.0081 | -0.0199 ± 0.0125 |
| fever_dev / original / macro_f1 | 0.8976 ± 0.0013 | 0.7226 ± 0.0116 | 0.7465 ± 0.0067 | -0.1750 ± 0.0103 | -0.0238 ± 0.0149 |
| fever_dev / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| fever_dev / original / SUPPORTS/precision | 0.8797 ± 0.0030 | 0.7335 ± 0.0126 | 0.7856 ± 0.0120 | -0.1461 ± 0.0139 | -0.0521 ± 0.0013 |
| fever_dev / original / SUPPORTS/recall | 0.9557 ± 0.0020 | 0.9788 ± 0.0052 | 0.9699 ± 0.0024 | 0.0232 ± 0.0072 | 0.0090 ± 0.0031 |
| fever_dev / original / REFUTES/precision | 0.8969 ± 0.0045 | 0.6560 ± 0.0141 | 0.6525 ± 0.0170 | -0.2409 ± 0.0105 | 0.0035 ± 0.0185 |
| fever_dev / original / REFUTES/recall | 0.8895 ± 0.0070 | 0.9340 ± 0.0081 | 0.9658 ± 0.0004 | 0.0445 ± 0.0059 | -0.0317 ± 0.0084 |
| fever_dev / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| hindi_test / original / accuracy | 0.8287 ± 0.0038 | 0.6541 ± 0.0164 | 0.6959 ± 0.0263 | -0.1746 ± 0.0126 | -0.0418 ± 0.0101 |
| hindi_test / original / macro_f1 | 0.8264 ± 0.0042 | 0.5956 ± 0.0296 | 0.6584 ± 0.0341 | -0.2308 ± 0.0257 | -0.0628 ± 0.0049 |
| hindi_test / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| hindi_test / original / SUPPORTS/precision | 0.8470 ± 0.0177 | 0.6733 ± 0.0445 | 0.7613 ± 0.0198 | -0.1737 ± 0.0622 | -0.0880 ± 0.0346 |
| hindi_test / original / SUPPORTS/recall | 0.9031 ± 0.0217 | 0.9385 ± 0.0217 | 0.9102 ± 0.0164 | 0.0355 ± 0.0000 | 0.0284 ± 0.0142 |
| hindi_test / original / REFUTES/precision | 0.7813 ± 0.0118 | 0.5934 ± 0.0616 | 0.5788 ± 0.0366 | -0.1879 ± 0.0606 | 0.0146 ± 0.0264 |
| hindi_test / original / REFUTES/recall | 0.8218 ± 0.0277 | 0.8994 ± 0.0303 | 0.9540 ± 0.0132 | 0.0776 ± 0.0172 | -0.0546 ± 0.0277 |
| hindi_test / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / accuracy | 0.4302 ± 0.0029 | 0.4540 ± 0.0169 | 0.4305 ± 0.0059 | 0.0238 ± 0.0188 | 0.0236 ± 0.0137 |
| xfact_test / original / macro_f1 | 0.3578 ± 0.0023 | 0.3909 ± 0.0311 | 0.3547 ± 0.0146 | 0.0331 ± 0.0289 | 0.0361 ± 0.0173 |
| xfact_test / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / SUPPORTS/precision | 0.4160 ± 0.0023 | 0.4278 ± 0.0071 | 0.4167 ± 0.0025 | 0.0119 ± 0.0091 | 0.0112 ± 0.0073 |
| xfact_test / original / SUPPORTS/recall | 0.9227 ± 0.0144 | 0.9325 ± 0.0160 | 0.9305 ± 0.0199 | 0.0098 ± 0.0116 | 0.0020 ± 0.0118 |
| xfact_test / original / REFUTES/precision | 0.5976 ± 0.0290 | 0.7007 ± 0.0236 | 0.6059 ± 0.0380 | 0.1031 ± 0.0517 | 0.0948 ± 0.0520 |
| xfact_test / original / REFUTES/recall | 0.0808 ± 0.0059 | 0.1145 ± 0.0399 | 0.0756 ± 0.0202 | 0.0337 ± 0.0342 | 0.0388 ± 0.0198 |
| xfact_test / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / predicted_refutes_rate | 0.0793 ± 0.0093 | 0.0950 ± 0.0299 | 0.0731 ± 0.0195 | 0.0156 ± 0.0222 | 0.0219 ± 0.0114 |
| xfact_test / original / gold_refutes_rate | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / overlap_high/n | 2552.0000 ± 0.0000 | 2552.0000 ± 0.0000 | 2552.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / overlap_high/accuracy | 0.4344 ± 0.0037 | 0.4560 ± 0.0171 | 0.4342 ± 0.0044 | 0.0216 ± 0.0163 | 0.0218 ± 0.0151 |
| xfact_test / original / overlap_high/REFUTES/recall | 0.0644 ± 0.0112 | 0.0960 ± 0.0411 | 0.0564 ± 0.0175 | 0.0316 ± 0.0300 | 0.0396 ± 0.0237 |
| xfact_test / original / overlap_high/SUPPORTS/recall | 0.9331 ± 0.0134 | 0.9411 ± 0.0155 | 0.9433 ± 0.0188 | 0.0080 ± 0.0092 | -0.0021 ± 0.0096 |
| xfact_test / original / overlap_low/n | 64.0000 ± 0.0000 | 64.0000 ± 0.0000 | 64.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / overlap_low/accuracy | 0.4115 ± 0.0631 | 0.6042 ± 0.0325 | 0.4531 ± 0.0625 | 0.1927 ± 0.0592 | 0.1510 ± 0.0771 |
| xfact_test / original / overlap_low/REFUTES/recall | 0.3116 ± 0.0763 | 0.5217 ± 0.0377 | 0.3768 ± 0.1197 | 0.2101 ± 0.0879 | 0.1449 ± 0.1274 |
| xfact_test / original / overlap_low/SUPPORTS/recall | 0.6667 ± 0.0556 | 0.8148 ± 0.0321 | 0.6481 ± 0.0849 | 0.1481 ± 0.0321 | 0.1667 ± 0.0556 |
| xfact_test / original / overlap_mid/n | 157.0000 ± 0.0000 | 157.0000 ± 0.0000 | 157.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / original / overlap_mid/accuracy | 0.3694 ± 0.0292 | 0.3609 ± 0.0301 | 0.3609 ± 0.0097 | -0.0085 ± 0.0571 | 0.0000 ± 0.0255 |
| xfact_test / original / overlap_mid/REFUTES/recall | 0.2012 ± 0.0406 | 0.1892 ± 0.0477 | 0.2042 ± 0.0188 | -0.0120 ± 0.0866 | -0.0150 ± 0.0316 |
| xfact_test / original / overlap_mid/SUPPORTS/recall | 0.7754 ± 0.0251 | 0.7754 ± 0.0453 | 0.7391 ± 0.0377 | -0.0000 ± 0.0652 | 0.0362 ± 0.0763 |
| xfact_test / masked_verdicts / accuracy | 0.4295 ± 0.0025 | 0.4533 ± 0.0172 | 0.4307 ± 0.0061 | 0.0238 ± 0.0189 | 0.0226 ± 0.0142 |
| xfact_test / masked_verdicts / macro_f1 | 0.3570 ± 0.0023 | 0.3901 ± 0.0312 | 0.3555 ± 0.0148 | 0.0331 ± 0.0289 | 0.0346 ± 0.0176 |
| xfact_test / masked_verdicts / macro_f1_drop | 0.0008 ± 0.0005 | 0.0008 ± 0.0010 | -0.0007 ± 0.0003 | -0.0000 ± 0.0005 | 0.0015 ± 0.0012 |
| xfact_test / masked_verdicts / SUPPORTS/precision | 0.4156 ± 0.0022 | 0.4274 ± 0.0073 | 0.4167 ± 0.0026 | 0.0119 ± 0.0091 | 0.0107 ± 0.0076 |
| xfact_test / masked_verdicts / SUPPORTS/recall | 0.9218 ± 0.0139 | 0.9317 ± 0.0158 | 0.9296 ± 0.0199 | 0.0098 ± 0.0133 | 0.0020 ± 0.0133 |
| xfact_test / masked_verdicts / REFUTES/precision | 0.5929 ± 0.0266 | 0.6966 ± 0.0287 | 0.6060 ± 0.0386 | 0.1037 ± 0.0548 | 0.0906 ± 0.0588 |
| xfact_test / masked_verdicts / REFUTES/recall | 0.0801 ± 0.0061 | 0.1139 ± 0.0398 | 0.0767 ± 0.0204 | 0.0337 ± 0.0342 | 0.0372 ± 0.0196 |
| xfact_test / masked_verdicts / changed_evidence_rows | 164.0000 ± 0.0000 | 164.0000 ± 0.0000 | 164.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / masked_verdicts / predicted_refutes_rate | 0.0793 ± 0.0092 | 0.0950 ± 0.0296 | 0.0740 ± 0.0196 | 0.0156 ± 0.0224 | 0.0209 ± 0.0110 |
| xfact_test / masked_verdicts / gold_refutes_rate | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / shuffled_evidence / accuracy | 0.5450 ± 0.0071 | 0.5705 ± 0.0073 | 0.5769 ± 0.0086 | 0.0255 ± 0.0087 | -0.0064 ± 0.0036 |
| xfact_test / shuffled_evidence / macro_f1 | 0.5213 ± 0.0025 | 0.5385 ± 0.0221 | 0.5325 ± 0.0290 | 0.0172 ± 0.0239 | 0.0060 ± 0.0117 |
| xfact_test / shuffled_evidence / macro_f1_drop | -0.1635 ± 0.0030 | -0.1476 ± 0.0474 | -0.1778 ± 0.0431 | 0.0159 ± 0.0459 | 0.0302 ± 0.0056 |
| xfact_test / shuffled_evidence / SUPPORTS/precision | 0.4455 ± 0.0044 | 0.4770 ± 0.0131 | 0.4868 ± 0.0145 | 0.0314 ± 0.0125 | -0.0099 ± 0.0078 |
| xfact_test / shuffled_evidence / SUPPORTS/recall | 0.3910 ± 0.0372 | 0.3823 ± 0.0988 | 0.3429 ± 0.1213 | -0.0087 ± 0.1360 | 0.0394 ± 0.0385 |
| xfact_test / shuffled_evidence / REFUTES/precision | 0.6023 ± 0.0015 | 0.6176 ± 0.0181 | 0.6159 ± 0.0172 | 0.0154 ± 0.0190 | 0.0018 ± 0.0031 |
| xfact_test / shuffled_evidence / REFUTES/recall | 0.6543 ± 0.0381 | 0.7041 ± 0.0650 | 0.7429 ± 0.0903 | 0.0497 ± 0.1029 | -0.0388 ± 0.0330 |
| xfact_test / shuffled_evidence / changed_evidence_rows | 2773.0000 ± 0.0000 | 2773.0000 ± 0.0000 | 2773.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_test / shuffled_evidence / predicted_refutes_rate | 0.6355 ± 0.0377 | 0.6682 ± 0.0788 | 0.7073 ± 0.1028 | 0.0327 ± 0.1164 | -0.0391 ± 0.0352 |
| xfact_test / shuffled_evidence / gold_refutes_rate | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.5849 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / accuracy | 0.2681 ± 0.0037 | 0.2936 ± 0.0226 | 0.2676 ± 0.0098 | 0.0255 ± 0.0202 | 0.0260 ± 0.0157 |
| xfact_ood / original / macro_f1 | 0.2447 ± 0.0042 | 0.2760 ± 0.0284 | 0.2438 ± 0.0129 | 0.0313 ± 0.0255 | 0.0321 ± 0.0190 |
| xfact_ood / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / SUPPORTS/precision | 0.2346 ± 0.0016 | 0.2422 ± 0.0054 | 0.2346 ± 0.0023 | 0.0076 ± 0.0045 | 0.0076 ± 0.0044 |
| xfact_ood / original / SUPPORTS/recall | 0.9696 ± 0.0053 | 0.9777 ± 0.0046 | 0.9706 ± 0.0046 | 0.0081 ± 0.0076 | 0.0071 ± 0.0046 |
| xfact_ood / original / REFUTES/precision | 0.8680 ± 0.0262 | 0.9299 ± 0.0104 | 0.8680 ± 0.0281 | 0.0619 ± 0.0165 | 0.0618 ± 0.0331 |
| xfact_ood / original / REFUTES/recall | 0.0596 ± 0.0033 | 0.0903 ± 0.0305 | 0.0587 ± 0.0131 | 0.0307 ± 0.0282 | 0.0316 ± 0.0201 |
| xfact_ood / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / predicted_refutes_rate | 0.0529 ± 0.0014 | 0.0747 ± 0.0245 | 0.0520 ± 0.0106 | 0.0218 ± 0.0233 | 0.0227 ± 0.0154 |
| xfact_ood / original / gold_refutes_rate | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / overlap_high/n | 1361.0000 ± 0.0000 | 1361.0000 ± 0.0000 | 1361.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / overlap_high/accuracy | 0.2601 ± 0.0034 | 0.2839 ± 0.0221 | 0.2589 ± 0.0085 | 0.0238 ± 0.0189 | 0.0250 ± 0.0161 |
| xfact_ood / original / overlap_high/REFUTES/recall | 0.0510 ± 0.0036 | 0.0804 ± 0.0299 | 0.0487 ± 0.0114 | 0.0294 ± 0.0263 | 0.0317 ± 0.0211 |
| xfact_ood / original / overlap_high/SUPPORTS/recall | 0.9751 ± 0.0037 | 0.9794 ± 0.0050 | 0.9773 ± 0.0032 | 0.0043 ± 0.0068 | 0.0022 ± 0.0037 |
| xfact_ood / original / overlap_low/n | 19.0000 ± 0.0000 | 19.0000 ± 0.0000 | 19.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / overlap_low/accuracy | 0.5614 ± 0.1096 | 0.4912 ± 0.0304 | 0.5088 ± 0.1096 | -0.0702 ± 0.1215 | -0.0175 ± 0.0804 |
| xfact_ood / original / overlap_low/REFUTES/recall | 0.4444 ± 0.1388 | 0.3556 ± 0.0385 | 0.4000 ± 0.1333 | -0.0889 ± 0.1540 | -0.0444 ± 0.1018 |
| xfact_ood / original / overlap_low/SUPPORTS/recall | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.9167 ± 0.1443 | 0.0000 ± 0.0000 | 0.0833 ± 0.1443 |
| xfact_ood / original / overlap_mid/n | 56.0000 ± 0.0000 | 56.0000 ± 0.0000 | 56.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / original / overlap_mid/accuracy | 0.3631 ± 0.0103 | 0.4643 ± 0.0472 | 0.3988 ± 0.0206 | 0.1012 ± 0.0449 | 0.0655 ± 0.0574 |
| xfact_ood / original / overlap_mid/REFUTES/recall | 0.1453 ± 0.0148 | 0.2564 ± 0.0678 | 0.1966 ± 0.0392 | 0.1111 ± 0.0783 | 0.0598 ± 0.0783 |
| xfact_ood / original / overlap_mid/SUPPORTS/recall | 0.8627 ± 0.0340 | 0.9412 ± 0.0000 | 0.8627 ± 0.0340 | 0.0784 ± 0.0340 | 0.0784 ± 0.0340 |
| xfact_ood / masked_verdicts / accuracy | 0.2686 ± 0.0036 | 0.2936 ± 0.0238 | 0.2674 ± 0.0104 | 0.0251 ± 0.0211 | 0.0262 ± 0.0161 |
| xfact_ood / masked_verdicts / macro_f1 | 0.2454 ± 0.0038 | 0.2759 ± 0.0298 | 0.2439 ± 0.0138 | 0.0305 ± 0.0268 | 0.0320 ± 0.0194 |
| xfact_ood / masked_verdicts / macro_f1_drop | -0.0007 ± 0.0007 | 0.0000 ± 0.0015 | -0.0001 ± 0.0010 | 0.0008 ± 0.0015 | 0.0001 ± 0.0005 |
| xfact_ood / masked_verdicts / SUPPORTS/precision | 0.2345 ± 0.0018 | 0.2422 ± 0.0058 | 0.2341 ± 0.0024 | 0.0077 ± 0.0047 | 0.0081 ± 0.0045 |
| xfact_ood / masked_verdicts / SUPPORTS/recall | 0.9686 ± 0.0070 | 0.9777 ± 0.0046 | 0.9676 ± 0.0046 | 0.0091 ± 0.0091 | 0.0101 ± 0.0046 |
| xfact_ood / masked_verdicts / REFUTES/precision | 0.8663 ± 0.0305 | 0.9296 ± 0.0112 | 0.8572 ± 0.0301 | 0.0633 ± 0.0202 | 0.0723 ± 0.0340 |
| xfact_ood / masked_verdicts / REFUTES/recall | 0.0605 ± 0.0027 | 0.0903 ± 0.0321 | 0.0593 ± 0.0141 | 0.0298 ± 0.0297 | 0.0310 ± 0.0206 |
| xfact_ood / masked_verdicts / changed_evidence_rows | 117.0000 ± 0.0000 | 117.0000 ± 0.0000 | 117.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / masked_verdicts / predicted_refutes_rate | 0.0539 ± 0.0011 | 0.0747 ± 0.0257 | 0.0532 ± 0.0113 | 0.0209 ± 0.0247 | 0.0216 ± 0.0157 |
| xfact_ood / masked_verdicts / gold_refutes_rate | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / shuffled_evidence / accuracy | 0.6209 ± 0.0122 | 0.6790 ± 0.0359 | 0.6632 ± 0.0598 | 0.0580 ± 0.0481 | 0.0158 ± 0.0278 |
| xfact_ood / shuffled_evidence / macro_f1 | 0.5218 ± 0.0134 | 0.5216 ± 0.0077 | 0.5201 ± 0.0056 | -0.0003 ± 0.0172 | 0.0014 ± 0.0063 |
| xfact_ood / shuffled_evidence / macro_f1_drop | -0.2772 ± 0.0093 | -0.2456 ± 0.0252 | -0.2763 ± 0.0131 | 0.0316 ± 0.0334 | 0.0307 ± 0.0142 |
| xfact_ood / shuffled_evidence / SUPPORTS/precision | 0.2625 ± 0.0203 | 0.2732 ± 0.0230 | 0.2775 ± 0.0292 | 0.0107 ± 0.0225 | -0.0043 ± 0.0063 |
| xfact_ood / shuffled_evidence / SUPPORTS/recall | 0.3678 ± 0.0846 | 0.2361 ± 0.0725 | 0.2756 ± 0.1277 | -0.1317 ± 0.1560 | -0.0395 ± 0.0685 |
| xfact_ood / shuffled_evidence / REFUTES/precision | 0.7881 ± 0.0124 | 0.7813 ± 0.0042 | 0.7838 ± 0.0071 | -0.0068 ± 0.0148 | -0.0025 ± 0.0045 |
| xfact_ood / shuffled_evidence / REFUTES/recall | 0.6962 ± 0.0408 | 0.8106 ± 0.0673 | 0.7784 ± 0.1148 | 0.1144 ± 0.1080 | 0.0322 ± 0.0562 |
| xfact_ood / shuffled_evidence / changed_evidence_rows | 1436.0000 ± 0.0000 | 1436.0000 ± 0.0000 | 1436.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_ood / shuffled_evidence / predicted_refutes_rate | 0.6815 ± 0.0508 | 0.7999 ± 0.0681 | 0.7660 ± 0.1175 | 0.1184 ± 0.1188 | 0.0339 ± 0.0590 |
| xfact_ood / shuffled_evidence / gold_refutes_rate | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.7709 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / refutes_recall | 0.0268 ± 0.0067 | 0.1477 ± 0.0403 | 0.0336 ± 0.0232 | 0.1208 ± 0.0374 | 0.1141 ± 0.0232 |
| xfact_hindi / original / refutes_caught | 4.0000 ± 1.0000 | 22.0000 ± 6.0000 | 5.0000 ± 3.4641 | 18.0000 ± 5.5678 | 17.0000 ± 3.4641 |
| xfact_hindi / original / refutes_recall_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / predicted_refutes_rate | 0.0268 ± 0.0067 | 0.1477 ± 0.0403 | 0.0336 ± 0.0232 | 0.1208 ± 0.0374 | 0.1141 ± 0.0232 |
| xfact_hindi / original / gold_refutes_rate | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / overlap_high/n | 144.0000 ± 0.0000 | 144.0000 ± 0.0000 | 144.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / overlap_high/accuracy | 0.0231 ± 0.0106 | 0.1250 ± 0.0417 | 0.0208 ± 0.0184 | 0.1019 ± 0.0313 | 0.1042 ± 0.0303 |
| xfact_hindi / original / overlap_high/REFUTES/recall | 0.0231 ± 0.0106 | 0.1250 ± 0.0417 | 0.0208 ± 0.0184 | 0.1019 ± 0.0313 | 0.1042 ± 0.0303 |
| xfact_hindi / original / overlap_low/n | 4.0000 ± 0.0000 | 4.0000 ± 0.0000 | 4.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / overlap_low/accuracy | 0.1667 ± 0.2887 | 1.0000 ± 0.0000 | 0.5000 ± 0.2500 | 0.8333 ± 0.2887 | 0.5000 ± 0.2500 |
| xfact_hindi / original / overlap_low/REFUTES/recall | 0.1667 ± 0.2887 | 1.0000 ± 0.0000 | 0.5000 ± 0.2500 | 0.8333 ± 0.2887 | 0.5000 ± 0.2500 |
| xfact_hindi / original / overlap_mid/n | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / overlap_mid/accuracy | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / original / overlap_mid/REFUTES/recall | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / masked_verdicts / refutes_recall | 0.0291 ± 0.0077 | 0.1477 ± 0.0507 | 0.0358 ± 0.0271 | 0.1186 ± 0.0504 | 0.1119 ± 0.0279 |
| xfact_hindi / masked_verdicts / refutes_caught | 4.3333 ± 1.1547 | 22.0000 ± 7.5498 | 5.3333 ± 4.0415 | 17.6667 ± 7.5056 | 16.6667 ± 4.1633 |
| xfact_hindi / masked_verdicts / refutes_recall_drop | -0.0022 ± 0.0039 | 0.0000 ± 0.0116 | -0.0022 ± 0.0039 | 0.0022 ± 0.0140 | 0.0022 ± 0.0077 |
| xfact_hindi / masked_verdicts / changed_evidence_rows | 58.0000 ± 0.0000 | 58.0000 ± 0.0000 | 58.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / masked_verdicts / predicted_refutes_rate | 0.0291 ± 0.0077 | 0.1477 ± 0.0507 | 0.0358 ± 0.0271 | 0.1186 ± 0.0504 | 0.1119 ± 0.0279 |
| xfact_hindi / masked_verdicts / gold_refutes_rate | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / shuffled_evidence / refutes_recall | 0.6868 ± 0.0911 | 0.8949 ± 0.0579 | 0.7629 ± 0.1424 | 0.2081 ± 0.1472 | 0.1320 ± 0.1108 |
| xfact_hindi / shuffled_evidence / refutes_caught | 102.3333 ± 13.5769 | 133.3333 ± 8.6217 | 113.6667 ± 21.2211 | 31.0000 ± 21.9317 | 19.6667 ± 16.5025 |
| xfact_hindi / shuffled_evidence / refutes_recall_drop | -0.6600 ± 0.0916 | -0.7472 ± 0.0194 | -0.7293 ± 0.1194 | -0.0872 ± 0.1109 | -0.0179 ± 0.1136 |
| xfact_hindi / shuffled_evidence / changed_evidence_rows | 149.0000 ± 0.0000 | 149.0000 ± 0.0000 | 149.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| xfact_hindi / shuffled_evidence / predicted_refutes_rate | 0.6868 ± 0.0911 | 0.8949 ± 0.0579 | 0.7629 ± 0.1424 | 0.2081 ± 0.1472 | 0.1320 ± 0.1108 |
| xfact_hindi / shuffled_evidence / gold_refutes_rate | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / accuracy | 0.6533 ± 0.0135 | 0.9570 ± 0.0032 | 0.7071 ± 0.0345 | 0.3036 ± 0.0147 | 0.2499 ± 0.0360 |
| test_time / original / macro_f1 | 0.6358 ± 0.0119 | 0.9472 ± 0.0037 | 0.6826 ± 0.0280 | 0.3114 ± 0.0136 | 0.2646 ± 0.0301 |
| test_time / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / SUPPORTS/precision | 0.4259 ± 0.0113 | 0.8808 ± 0.0103 | 0.4784 ± 0.0383 | 0.4549 ± 0.0186 | 0.4024 ± 0.0427 |
| test_time / original / SUPPORTS/recall | 0.8016 ± 0.0106 | 0.9729 ± 0.0024 | 0.7926 ± 0.0316 | 0.1713 ± 0.0106 | 0.1802 ± 0.0293 |
| test_time / original / REFUTES/precision | 0.8903 ± 0.0053 | 0.9895 ± 0.0009 | 0.8979 ± 0.0075 | 0.0992 ± 0.0048 | 0.0916 ± 0.0067 |
| test_time / original / REFUTES/recall | 0.5983 ± 0.0191 | 0.9510 ± 0.0049 | 0.6753 ± 0.0579 | 0.3528 ± 0.0208 | 0.2757 ± 0.0590 |
| test_time / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / predicted_refutes_rate | 0.4900 ± 0.0149 | 0.7008 ± 0.0039 | 0.5486 ± 0.0502 | 0.2108 ± 0.0161 | 0.1522 ± 0.0503 |
| test_time / original / gold_refutes_rate | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / overlap_high/n | 827.0000 ± 0.0000 | 827.0000 ± 0.0000 | 827.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / overlap_high/accuracy | 0.6239 ± 0.0231 | 0.9605 ± 0.0049 | 0.6566 ± 0.0286 | 0.3366 ± 0.0261 | 0.3039 ± 0.0248 |
| test_time / original / overlap_high/REFUTES/recall | 0.4288 ± 0.0450 | 0.9366 ± 0.0069 | 0.4772 ± 0.0538 | 0.5078 ± 0.0508 | 0.4594 ± 0.0481 |
| test_time / original / overlap_high/SUPPORTS/recall | 0.8784 ± 0.0143 | 0.9916 ± 0.0028 | 0.8904 ± 0.0158 | 0.1133 ± 0.0116 | 0.1012 ± 0.0168 |
| test_time / original / overlap_low/n | 902.0000 ± 0.0000 | 902.0000 ± 0.0000 | 902.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / overlap_low/accuracy | 0.6948 ± 0.0050 | 0.9579 ± 0.0069 | 0.7934 ± 0.0661 | 0.2631 ± 0.0072 | 0.1644 ± 0.0684 |
| test_time / original / overlap_low/REFUTES/recall | 0.6948 ± 0.0050 | 0.9579 ± 0.0069 | 0.7934 ± 0.0661 | 0.2631 ± 0.0072 | 0.1644 ± 0.0684 |
| test_time / original / overlap_mid/n | 1446.0000 ± 0.0000 | 1446.0000 ± 0.0000 | 1446.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / original / overlap_mid/accuracy | 0.6443 ± 0.0147 | 0.9544 ± 0.0042 | 0.6821 ± 0.0297 | 0.3101 ± 0.0143 | 0.2722 ± 0.0336 |
| test_time / original / overlap_mid/REFUTES/recall | 0.5901 ± 0.0218 | 0.9517 ± 0.0065 | 0.6607 ± 0.0631 | 0.3616 ± 0.0224 | 0.2910 ± 0.0662 |
| test_time / original / overlap_mid/SUPPORTS/recall | 0.7465 ± 0.0111 | 0.9594 ± 0.0050 | 0.7226 ± 0.0438 | 0.2129 ± 0.0110 | 0.2369 ± 0.0388 |
| test_time / masked_verdicts / accuracy | 0.6492 ± 0.0120 | 0.9474 ± 0.0031 | 0.7010 ± 0.0334 | 0.2982 ± 0.0140 | 0.2464 ± 0.0336 |
| test_time / masked_verdicts / macro_f1 | 0.6317 ± 0.0104 | 0.9358 ± 0.0035 | 0.6765 ± 0.0273 | 0.3041 ± 0.0129 | 0.2593 ± 0.0277 |
| test_time / masked_verdicts / macro_f1_drop | 0.0041 ± 0.0016 | 0.0114 ± 0.0014 | 0.0061 ± 0.0024 | 0.0072 ± 0.0013 | 0.0052 ± 0.0030 |
| test_time / masked_verdicts / SUPPORTS/precision | 0.4220 ± 0.0097 | 0.8587 ± 0.0111 | 0.4714 ± 0.0360 | 0.4367 ± 0.0191 | 0.3873 ± 0.0377 |
| test_time / masked_verdicts / SUPPORTS/recall | 0.7957 ± 0.0119 | 0.9647 ± 0.0036 | 0.7857 ± 0.0250 | 0.1690 ± 0.0105 | 0.1791 ± 0.0235 |
| test_time / masked_verdicts / REFUTES/precision | 0.8869 ± 0.0052 | 0.9863 ± 0.0013 | 0.8939 ± 0.0042 | 0.0994 ± 0.0041 | 0.0924 ± 0.0032 |
| test_time / masked_verdicts / REFUTES/recall | 0.5948 ± 0.0180 | 0.9410 ± 0.0056 | 0.6695 ± 0.0546 | 0.3461 ± 0.0208 | 0.2714 ± 0.0545 |
| test_time / masked_verdicts / changed_evidence_rows | 787.0000 ± 0.0000 | 787.0000 ± 0.0000 | 787.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / masked_verdicts / predicted_refutes_rate | 0.4890 ± 0.0148 | 0.6956 ± 0.0051 | 0.5462 ± 0.0464 | 0.2066 ± 0.0167 | 0.1494 ± 0.0459 |
| test_time / masked_verdicts / gold_refutes_rate | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / shuffled_evidence / accuracy | 0.6658 ± 0.0291 | 0.8473 ± 0.0009 | 0.6950 ± 0.0209 | 0.1815 ± 0.0300 | 0.1523 ± 0.0202 |
| test_time / shuffled_evidence / macro_f1 | 0.5050 ± 0.0029 | 0.7873 ± 0.0062 | 0.4955 ± 0.0354 | 0.2823 ± 0.0059 | 0.2918 ± 0.0314 |
| test_time / shuffled_evidence / macro_f1_drop | 0.1309 ± 0.0135 | 0.1599 ± 0.0097 | 0.1872 ± 0.0578 | 0.0290 ± 0.0196 | -0.0273 ± 0.0563 |
| test_time / shuffled_evidence / SUPPORTS/precision | 0.3100 ± 0.0347 | 0.8005 ± 0.0370 | 0.3403 ± 0.0303 | 0.4905 ± 0.0716 | 0.4602 ± 0.0615 |
| test_time / shuffled_evidence / SUPPORTS/recall | 0.1795 ± 0.0390 | 0.5849 ± 0.0423 | 0.1322 ± 0.0877 | 0.4054 ± 0.0812 | 0.4527 ± 0.0621 |
| test_time / shuffled_evidence / REFUTES/precision | 0.7351 ± 0.0034 | 0.8599 ± 0.0102 | 0.7375 ± 0.0076 | 0.1248 ± 0.0070 | 0.1224 ± 0.0041 |
| test_time / shuffled_evidence / REFUTES/recall | 0.8465 ± 0.0544 | 0.9449 ± 0.0169 | 0.9041 ± 0.0600 | 0.0983 ± 0.0712 | 0.0407 ± 0.0507 |
| test_time / shuffled_evidence / changed_evidence_rows | 3175.0000 ± 0.0000 | 3175.0000 ± 0.0000 | 3175.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_time / shuffled_evidence / predicted_refutes_rate | 0.8395 ± 0.0502 | 0.8014 ± 0.0238 | 0.8943 ± 0.0673 | -0.0381 ± 0.0739 | -0.0929 ± 0.0538 |
| test_time / shuffled_evidence / gold_refutes_rate | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.7291 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / accuracy | 0.6566 ± 0.0564 | 0.9546 ± 0.0032 | 0.7231 ± 0.0264 | 0.2981 ± 0.0535 | 0.2315 ± 0.0280 |
| test_publisher / original / macro_f1 | 0.5846 ± 0.0458 | 0.9264 ± 0.0057 | 0.6389 ± 0.0216 | 0.3417 ± 0.0406 | 0.2874 ± 0.0216 |
| test_publisher / original / macro_f1_drop | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / SUPPORTS/precision | 0.3001 ± 0.0437 | 0.8318 ± 0.0106 | 0.3567 ± 0.0251 | 0.5317 ± 0.0467 | 0.4751 ± 0.0354 |
| test_publisher / original / SUPPORTS/recall | 0.6667 ± 0.0101 | 0.9362 ± 0.0225 | 0.6714 ± 0.0615 | 0.2695 ± 0.0151 | 0.2648 ± 0.0448 |
| test_publisher / original / REFUTES/precision | 0.8993 ± 0.0110 | 0.9857 ± 0.0050 | 0.9113 ± 0.0128 | 0.0864 ± 0.0062 | 0.0744 ± 0.0082 |
| test_publisher / original / REFUTES/recall | 0.6543 ± 0.0673 | 0.9586 ± 0.0036 | 0.7344 ± 0.0381 | 0.3043 ± 0.0685 | 0.2242 ± 0.0410 |
| test_publisher / original / changed_evidence_rows | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / predicted_refutes_rate | 0.5968 ± 0.0542 | 0.7984 ± 0.0063 | 0.6617 ± 0.0388 | 0.2015 ± 0.0589 | 0.1366 ± 0.0400 |
| test_publisher / original / gold_refutes_rate | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / overlap_high/n | 673.0000 ± 0.0000 | 673.0000 ± 0.0000 | 673.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / overlap_high/accuracy | 0.5998 ± 0.0818 | 0.9663 ± 0.0031 | 0.6112 ± 0.0534 | 0.3665 ± 0.0789 | 0.3551 ± 0.0518 |
| test_publisher / original / overlap_high/REFUTES/recall | 0.5493 ± 0.1188 | 0.9770 ± 0.0045 | 0.5500 ± 0.0718 | 0.4276 ± 0.1220 | 0.4269 ± 0.0762 |
| test_publisher / original / overlap_high/SUPPORTS/recall | 0.7111 ± 0.0137 | 0.9429 ± 0.0172 | 0.7460 ± 0.0361 | 0.2317 ± 0.0192 | 0.1968 ± 0.0244 |
| test_publisher / original / overlap_low/n | 903.0000 ± 0.0000 | 903.0000 ± 0.0000 | 903.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / overlap_low/accuracy | 0.7128 ± 0.0451 | 0.9542 ± 0.0026 | 0.8121 ± 0.0488 | 0.2414 ± 0.0432 | 0.1421 ± 0.0513 |
| test_publisher / original / overlap_low/REFUTES/recall | 0.7119 ± 0.0459 | 0.9551 ± 0.0026 | 0.8128 ± 0.0486 | 0.2432 ± 0.0440 | 0.1424 ± 0.0512 |
| test_publisher / original / overlap_low/SUPPORTS/recall | 0.9167 ± 0.1443 | 0.7500 ± 0.0000 | 0.6667 ± 0.1443 | -0.1667 ± 0.1443 | 0.0833 ± 0.1443 |
| test_publisher / original / overlap_mid/n | 1193.0000 ± 0.0000 | 1193.0000 ± 0.0000 | 1193.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / original / overlap_mid/accuracy | 0.6460 ± 0.0514 | 0.9483 ± 0.0039 | 0.7189 ± 0.0276 | 0.3023 ± 0.0479 | 0.2294 ± 0.0285 |
| test_publisher / original / overlap_mid/REFUTES/recall | 0.6509 ± 0.0637 | 0.9528 ± 0.0066 | 0.7508 ± 0.0410 | 0.3019 ± 0.0665 | 0.2020 ± 0.0456 |
| test_publisher / original / overlap_mid/SUPPORTS/recall | 0.6300 ± 0.0134 | 0.9338 ± 0.0269 | 0.6158 ± 0.0832 | 0.3038 ± 0.0134 | 0.3180 ± 0.0627 |
| test_publisher / masked_verdicts / accuracy | 0.6259 ± 0.0338 | 0.9345 ± 0.0033 | 0.6928 ± 0.0263 | 0.3087 ± 0.0337 | 0.2417 ± 0.0295 |
| test_publisher / masked_verdicts / macro_f1 | 0.5586 ± 0.0264 | 0.8933 ± 0.0049 | 0.6109 ± 0.0184 | 0.3347 ± 0.0248 | 0.2824 ± 0.0229 |
| test_publisher / masked_verdicts / macro_f1_drop | 0.0260 ± 0.0195 | 0.0331 ± 0.0037 | 0.0281 ± 0.0115 | 0.0071 ± 0.0169 | 0.0050 ± 0.0087 |
| test_publisher / masked_verdicts / SUPPORTS/precision | 0.2745 ± 0.0220 | 0.7855 ± 0.0181 | 0.3242 ± 0.0201 | 0.5110 ± 0.0363 | 0.4613 ± 0.0360 |
| test_publisher / masked_verdicts / SUPPORTS/recall | 0.6566 ± 0.0081 | 0.8737 ± 0.0229 | 0.6532 ± 0.0437 | 0.2171 ± 0.0223 | 0.2204 ± 0.0239 |
| test_publisher / masked_verdicts / REFUTES/precision | 0.8918 ± 0.0067 | 0.9718 ± 0.0049 | 0.9028 ± 0.0085 | 0.0800 ± 0.0019 | 0.0690 ± 0.0036 |
| test_publisher / masked_verdicts / REFUTES/recall | 0.6192 ± 0.0411 | 0.9478 ± 0.0067 | 0.7014 ± 0.0379 | 0.3286 ± 0.0457 | 0.2464 ± 0.0401 |
| test_publisher / masked_verdicts / changed_evidence_rows | 786.0000 ± 0.0000 | 786.0000 ± 0.0000 | 786.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / masked_verdicts / predicted_refutes_rate | 0.5698 ± 0.0338 | 0.8007 ± 0.0091 | 0.6379 ± 0.0370 | 0.2309 ± 0.0414 | 0.1628 ± 0.0365 |
| test_publisher / masked_verdicts / gold_refutes_rate | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / shuffled_evidence / accuracy | 0.6924 ± 0.0589 | 0.8784 ± 0.0105 | 0.7565 ± 0.0228 | 0.1860 ± 0.0672 | 0.1219 ± 0.0286 |
| test_publisher / shuffled_evidence / macro_f1 | 0.4958 ± 0.0156 | 0.7813 ± 0.0142 | 0.5092 ± 0.0334 | 0.2855 ± 0.0175 | 0.2721 ± 0.0390 |
| test_publisher / shuffled_evidence / macro_f1_drop | 0.0889 ± 0.0612 | 0.1451 ± 0.0141 | 0.1297 ± 0.0284 | 0.0562 ± 0.0545 | 0.0154 ± 0.0307 |
| test_publisher / shuffled_evidence / SUPPORTS/precision | 0.1767 ± 0.0263 | 0.6887 ± 0.0466 | 0.2059 ± 0.0489 | 0.5119 ± 0.0382 | 0.4827 ± 0.0828 |
| test_publisher / shuffled_evidence / SUPPORTS/recall | 0.2110 ± 0.1217 | 0.5907 ± 0.0105 | 0.1398 ± 0.0867 | 0.3797 ± 0.1277 | 0.4509 ± 0.0777 |
| test_publisher / shuffled_evidence / REFUTES/precision | 0.8228 ± 0.0047 | 0.9133 ± 0.0024 | 0.8263 ± 0.0084 | 0.0905 ± 0.0062 | 0.0871 ± 0.0081 |
| test_publisher / shuffled_evidence / REFUTES/recall | 0.7975 ± 0.0982 | 0.9412 ± 0.0124 | 0.8910 ± 0.0445 | 0.1437 ± 0.1088 | 0.0502 ± 0.0458 |
| test_publisher / shuffled_evidence / changed_evidence_rows | 2769.0000 ± 0.0000 | 2769.0000 ± 0.0000 | 2769.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
| test_publisher / shuffled_evidence / predicted_refutes_rate | 0.7960 ± 0.1023 | 0.8459 ± 0.0101 | 0.8855 ± 0.0513 | 0.0500 ± 0.1117 | -0.0396 ± 0.0490 |
| test_publisher / shuffled_evidence / gold_refutes_rate | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.8209 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 |
