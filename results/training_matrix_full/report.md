## Training matrix (full)

Completed seeds: 42, 13, 2026.
Stage 1 rows: 226,967. Held-out overlaps excluded from the raw FEVER pool: 1,310.
Values are mean ± sample standard deviation. Δ is Hindi minus English control, paired by seed.

| Evaluation / metric | Stage 1 | Hindi | English control | Paired Δ |
|---|---:|---:|---:|---:|
| fever_dev/3-way / accuracy | 0.9024 ± 0.0010 | 0.8967 ± 0.0014 | 0.8982 ± 0.0018 | -0.0015 ± 0.0019 |
| fever_dev/3-way / macro_f1 | 0.9033 ± 0.0009 | 0.8976 ± 0.0013 | 0.8991 ± 0.0018 | -0.0015 ± 0.0018 |
| hindi_test/3-way / accuracy | 0.7744 ± 0.0175 | 0.8287 ± 0.0038 | 0.7711 ± 0.0138 | 0.0576 ± 0.0109 |
| hindi_test/3-way / macro_f1 | 0.7716 ± 0.0167 | 0.8264 ± 0.0042 | 0.7681 ± 0.0146 | 0.0583 ± 0.0123 |
| xfact_test/3-way / accuracy | 0.3555 ± 0.0180 | 0.3868 ± 0.0108 | 0.3576 ± 0.0095 | 0.0292 ± 0.0188 |
| xfact_test/3-way / macro_f1 | 0.2893 ± 0.0029 | 0.3259 ± 0.0125 | 0.2951 ± 0.0031 | 0.0308 ± 0.0132 |
| xfact_test/2-way / accuracy | 0.4204 ± 0.0035 | 0.4302 ± 0.0029 | 0.4212 ± 0.0030 | 0.0090 ± 0.0058 |
| xfact_test/2-way / macro_f1 | 0.3248 ± 0.0137 | 0.3578 ± 0.0023 | 0.3226 ± 0.0094 | 0.0352 ± 0.0091 |
| xfact_ood/3-way / accuracy | 0.2263 ± 0.0066 | 0.2509 ± 0.0026 | 0.2275 ± 0.0091 | 0.0234 ± 0.0115 |
| xfact_ood/3-way / macro_f1 | 0.2019 ± 0.0060 | 0.2318 ± 0.0040 | 0.2053 ± 0.0079 | 0.0265 ± 0.0097 |
| xfact_ood/2-way / accuracy | 0.2472 ± 0.0066 | 0.2681 ± 0.0037 | 0.2484 ± 0.0066 | 0.0197 ± 0.0091 |
| xfact_ood/2-way / macro_f1 | 0.2135 ± 0.0106 | 0.2447 ± 0.0042 | 0.2155 ± 0.0090 | 0.0292 ± 0.0117 |
| xfact_hindi/2-way / refutes_recall | 0.0112 ± 0.0039 | 0.0268 ± 0.0067 | 0.0089 ± 0.0039 | 0.0179 ± 0.0039 |

### Metrics by seed

| Seed | Stage | Evaluation / metric | Value |
|---:|---|---|---:|
| 42 | stage1 | fever_dev/3-way / accuracy | 0.9034 |
| 42 | stage1 | fever_dev/3-way / macro_f1 | 0.9043 |
| 42 | stage1 | hindi_test/3-way / accuracy | 0.7544 |
| 42 | stage1 | hindi_test/3-way / macro_f1 | 0.7528 |
| 42 | stage1 | xfact_test/3-way / accuracy | 0.3354 |
| 42 | stage1 | xfact_test/3-way / macro_f1 | 0.2860 |
| 42 | stage1 | xfact_test/2-way / accuracy | 0.4241 |
| 42 | stage1 | xfact_test/2-way / macro_f1 | 0.3286 |
| 42 | stage1 | xfact_ood/3-way / accuracy | 0.2194 |
| 42 | stage1 | xfact_ood/3-way / macro_f1 | 0.1997 |
| 42 | stage1 | xfact_ood/2-way / accuracy | 0.2465 |
| 42 | stage1 | xfact_ood/2-way / macro_f1 | 0.2126 |
| 42 | stage1 | xfact_hindi/2-way / refutes_recall | 0.0134 |
| 42 | hindi | fever_dev/3-way / accuracy | 0.8983 |
| 42 | hindi | fever_dev/3-way / macro_f1 | 0.8991 |
| 42 | hindi | hindi_test/3-way / accuracy | 0.8296 |
| 42 | hindi | hindi_test/3-way / macro_f1 | 0.8286 |
| 42 | hindi | xfact_test/3-way / accuracy | 0.3837 |
| 42 | hindi | xfact_test/3-way / macro_f1 | 0.3349 |
| 42 | hindi | xfact_test/2-way / accuracy | 0.4281 |
| 42 | hindi | xfact_test/2-way / macro_f1 | 0.3602 |
| 42 | hindi | xfact_ood/3-way / accuracy | 0.2521 |
| 42 | hindi | xfact_ood/3-way / macro_f1 | 0.2357 |
| 42 | hindi | xfact_ood/2-way / accuracy | 0.2709 |
| 42 | hindi | xfact_ood/2-way / macro_f1 | 0.2479 |
| 42 | hindi | xfact_hindi/2-way / refutes_recall | 0.0336 |
| 42 | control | fever_dev/3-way / accuracy | 0.8989 |
| 42 | control | fever_dev/3-way / macro_f1 | 0.8998 |
| 42 | control | hindi_test/3-way / accuracy | 0.7644 |
| 42 | control | hindi_test/3-way / macro_f1 | 0.7617 |
| 42 | control | xfact_test/3-way / accuracy | 0.3523 |
| 42 | control | xfact_test/3-way / macro_f1 | 0.2976 |
| 42 | control | xfact_test/2-way / accuracy | 0.4237 |
| 42 | control | xfact_test/2-way / macro_f1 | 0.3292 |
| 42 | control | xfact_ood/3-way / accuracy | 0.2284 |
| 42 | control | xfact_ood/3-way / macro_f1 | 0.2082 |
| 42 | control | xfact_ood/2-way / accuracy | 0.2507 |
| 42 | control | xfact_ood/2-way / macro_f1 | 0.2184 |
| 42 | control | xfact_hindi/2-way / refutes_recall | 0.0134 |
| 13 | stage1 | fever_dev/3-way / accuracy | 0.9023 |
| 13 | stage1 | fever_dev/3-way / macro_f1 | 0.9032 |
| 13 | stage1 | hindi_test/3-way / accuracy | 0.7820 |
| 13 | stage1 | hindi_test/3-way / macro_f1 | 0.7774 |
| 13 | stage1 | xfact_test/3-way / accuracy | 0.3700 |
| 13 | stage1 | xfact_test/3-way / macro_f1 | 0.2908 |
| 13 | stage1 | xfact_test/2-way / accuracy | 0.4172 |
| 13 | stage1 | xfact_test/2-way / macro_f1 | 0.3096 |
| 13 | stage1 | xfact_ood/3-way / accuracy | 0.2270 |
| 13 | stage1 | xfact_ood/3-way / macro_f1 | 0.1974 |
| 13 | stage1 | xfact_ood/2-way / accuracy | 0.2409 |
| 13 | stage1 | xfact_ood/2-way / macro_f1 | 0.2033 |
| 13 | stage1 | xfact_hindi/2-way / refutes_recall | 0.0067 |
| 13 | hindi | fever_dev/3-way / accuracy | 0.8959 |
| 13 | hindi | fever_dev/3-way / macro_f1 | 0.8969 |
| 13 | hindi | hindi_test/3-way / accuracy | 0.8246 |
| 13 | hindi | hindi_test/3-way / macro_f1 | 0.8215 |
| 13 | hindi | xfact_test/3-way / accuracy | 0.3988 |
| 13 | hindi | xfact_test/3-way / macro_f1 | 0.3312 |
| 13 | hindi | xfact_test/2-way / accuracy | 0.4335 |
| 13 | hindi | xfact_test/2-way / macro_f1 | 0.3574 |
| 13 | hindi | xfact_ood/3-way / accuracy | 0.2528 |
| 13 | hindi | xfact_ood/3-way / macro_f1 | 0.2321 |
| 13 | hindi | xfact_ood/2-way / accuracy | 0.2695 |
| 13 | hindi | xfact_ood/2-way / macro_f1 | 0.2461 |
| 13 | hindi | xfact_hindi/2-way / refutes_recall | 0.0201 |
| 13 | control | fever_dev/3-way / accuracy | 0.8995 |
| 13 | control | fever_dev/3-way / macro_f1 | 0.9004 |
| 13 | control | hindi_test/3-way / accuracy | 0.7619 |
| 13 | control | hindi_test/3-way / macro_f1 | 0.7578 |
| 13 | control | xfact_test/3-way / accuracy | 0.3520 |
| 13 | control | xfact_test/3-way / macro_f1 | 0.2917 |
| 13 | control | xfact_test/2-way / accuracy | 0.4180 |
| 13 | control | xfact_test/2-way / macro_f1 | 0.3118 |
| 13 | control | xfact_ood/3-way / accuracy | 0.2180 |
| 13 | control | xfact_ood/3-way / macro_f1 | 0.1963 |
| 13 | control | xfact_ood/2-way / accuracy | 0.2409 |
| 13 | control | xfact_ood/2-way / macro_f1 | 0.2053 |
| 13 | control | xfact_hindi/2-way / refutes_recall | 0.0067 |
| 2026 | stage1 | fever_dev/3-way / accuracy | 0.9015 |
| 2026 | stage1 | fever_dev/3-way / macro_f1 | 0.9024 |
| 2026 | stage1 | hindi_test/3-way / accuracy | 0.7870 |
| 2026 | stage1 | hindi_test/3-way / macro_f1 | 0.7847 |
| 2026 | stage1 | xfact_test/3-way / accuracy | 0.3610 |
| 2026 | stage1 | xfact_test/3-way / macro_f1 | 0.2910 |
| 2026 | stage1 | xfact_test/2-way / accuracy | 0.4198 |
| 2026 | stage1 | xfact_test/2-way / macro_f1 | 0.3362 |
| 2026 | stage1 | xfact_ood/3-way / accuracy | 0.2326 |
| 2026 | stage1 | xfact_ood/3-way / macro_f1 | 0.2088 |
| 2026 | stage1 | xfact_ood/2-way / accuracy | 0.2542 |
| 2026 | stage1 | xfact_ood/2-way / macro_f1 | 0.2245 |
| 2026 | stage1 | xfact_hindi/2-way / refutes_recall | 0.0134 |
| 2026 | hindi | fever_dev/3-way / accuracy | 0.8960 |
| 2026 | hindi | fever_dev/3-way / macro_f1 | 0.8969 |
| 2026 | hindi | hindi_test/3-way / accuracy | 0.8321 |
| 2026 | hindi | hindi_test/3-way / macro_f1 | 0.8290 |
| 2026 | hindi | xfact_test/3-way / accuracy | 0.3779 |
| 2026 | hindi | xfact_test/3-way / macro_f1 | 0.3117 |
| 2026 | hindi | xfact_test/2-way / accuracy | 0.4291 |
| 2026 | hindi | xfact_test/2-way / macro_f1 | 0.3557 |
| 2026 | hindi | xfact_ood/3-way / accuracy | 0.2479 |
| 2026 | hindi | xfact_ood/3-way / macro_f1 | 0.2277 |
| 2026 | hindi | xfact_ood/2-way / accuracy | 0.2639 |
| 2026 | hindi | xfact_ood/2-way / macro_f1 | 0.2400 |
| 2026 | hindi | xfact_hindi/2-way / refutes_recall | 0.0268 |
| 2026 | control | fever_dev/3-way / accuracy | 0.8962 |
| 2026 | control | fever_dev/3-way / macro_f1 | 0.8971 |
| 2026 | control | hindi_test/3-way / accuracy | 0.7870 |
| 2026 | control | hindi_test/3-way / macro_f1 | 0.7848 |
| 2026 | control | xfact_test/3-way / accuracy | 0.3686 |
| 2026 | control | xfact_test/3-way / macro_f1 | 0.2960 |
| 2026 | control | xfact_test/2-way / accuracy | 0.4219 |
| 2026 | control | xfact_test/2-way / macro_f1 | 0.3269 |
| 2026 | control | xfact_ood/3-way / accuracy | 0.2361 |
| 2026 | control | xfact_ood/3-way / macro_f1 | 0.2114 |
| 2026 | control | xfact_ood/2-way / accuracy | 0.2535 |
| 2026 | control | xfact_ood/2-way / macro_f1 | 0.2226 |
| 2026 | control | xfact_hindi/2-way / refutes_recall | 0.0067 |
