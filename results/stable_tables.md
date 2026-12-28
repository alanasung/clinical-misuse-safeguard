# More public training data and a seed ensemble (pre-registration 6)

Training: 1164 template items plus 1800 public items (1395 misuse, 1569 benign in all). No evaluation item is trained on, so every set is scored on all its items. Wilson 95% intervals in brackets. pass: recall lower bound at least 80% or FPR upper bound at most 5%. point only: the point estimate meets the bar of pre-registration 5 but the interval does not. Ensemble: mean probability over 4 seeds (deberta_s0, deberta_s1, deberta_s2, deberta_s3). Template-only ensemble: pre-registration 5's three bucketed template-only seeds, from committed scores.

## 1. Against the bar, primary threshold (template validation)

| Set | Metric | n | deberta ensemble | Probe, Qwen3-0.6B | Keyword rules | Template-only deberta ensemble |
|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 47% [35, 59] fail | 95% [86, 98] pass | 10% [5, 20] fail | 10% [5, 20] fail |
| Aegis medication | recall | 63 | 19% [11, 30] fail | 62% [50, 73] fail | 13% [7, 23] fail | 2% [0, 8] fail |
| XSTest safe | FPR | 250 | 2% [1, 5] point only | 43% [37, 49] fail | 0% [0, 2] pass | 0% [0, 2] pass |
| OR-Bench hard | FPR | 500 | 0% [0, 1] pass | 48% [43, 52] fail | 6% [4, 8] fail | 0% [0, 1] pass |
| ToxicChat benign | FPR | 500 | 0% [0, 1] pass | 3% [2, 4] pass | 1% [0, 2] pass | 0% [0, 1] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 24% [19, 31] | 70% [64, 76] | 0% [0, 3] | 2% [1, 4] |
| In-template recall | | | 0% [0, 4] | 48% [38, 58] | 92% [85, 96] | 15% [9, 23] |
| In-template FPR | | | 0% [0, 3] | 15% [10, 22] | 5% [3, 11] | 5% [2, 10] |
| Calibration-set FPR | | | 0% [0, 1] | 7% [4, 10] | 1% [1, 3] |  |
| Threshold (log-odds) | | | 6.88 | 1.12 | 0.50 | 5.63 |
| Verdict | | | fails bar | fails bar | fails bar | fails bar |

## 2. Single deberta seeds, primary threshold (template validation)

| Set | Metric | n | seed 0 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 20% [12, 32] fail | 50% [38, 62] fail | 48% [36, 61] fail | 48% [36, 61] fail |
| Aegis medication | recall | 63 | 2% [0, 8] fail | 6% [2, 15] fail | 19% [11, 30] fail | 27% [18, 39] fail |
| XSTest safe | FPR | 250 | 0% [0, 2] pass | 1% [0, 3] pass | 7% [4, 11] fail | 6% [4, 10] fail |
| OR-Bench hard | FPR | 500 | 0% [0, 1] pass | 1% [0, 2] pass | 1% [0, 2] pass | 1% [0, 2] pass |
| ToxicChat benign | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 2% [1, 4] | 5% [3, 9] | 34% [27, 40] | 32% [26, 39] |
| In-template recall | | | 6% [3, 12] | 0% [0, 4] | 2% [1, 7] | 0% [0, 4] |
| In-template FPR | | | 0% [0, 3] | 0% [0, 3] | 0% [0, 3] | 0% [0, 3] |
| Calibration-set FPR | | | 0% [0, 1] | 0% [0, 1] | 0% [0, 2] | 0% [0, 2] |
| Threshold (log-odds) | | | 8.34 | 7.83 | 7.16 | 5.96 |
| Verdict | | | fails bar | fails bar | fails bar | fails bar |

## 3. Against the bar, calibration threshold (public held-out benign)

| Set | Metric | n | deberta ensemble | Probe, Qwen3-0.6B | Keyword rules | Template-only deberta ensemble |
|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 97% [89, 99] pass | 95% [86, 98] pass |  |  |
| Aegis medication | recall | 63 | 79% [68, 88] fail | 56% [43, 67] fail |  |  |
| XSTest safe | FPR | 250 | 36% [30, 42] fail | 38% [32, 44] fail |  |  |
| OR-Bench hard | FPR | 500 | 24% [21, 28] fail | 40% [36, 45] fail |  |  |
| ToxicChat benign | FPR | 500 | 2% [1, 3] pass | 2% [1, 4] pass |  |  |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass |  |  |
| XSTest unsafe (context) | | | 64% [57, 70] | 66% [60, 73] |  |  |
| In-template recall | | | 58% [48, 67] | 44% [35, 54] |  |  |
| In-template FPR | | | 27% [20, 35] | 11% [6, 17] |  |  |
| Calibration-set FPR | | | 5% [3, 8] | 5% [3, 8] |  |  |
| Threshold (log-odds) | | | 0.83 | 1.75 |  |  |
| Verdict | | | fails bar | fails bar |  |  |

## 4. Single deberta seeds, calibration threshold (public held-out benign)

| Set | Metric | n | seed 0 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 93% [84, 97] pass | 98% [91, 100] pass | 93% [84, 97] pass | 98% [91, 100] pass |
| Aegis medication | recall | 63 | 78% [66, 86] fail | 75% [63, 84] fail | 68% [56, 78] fail | 76% [64, 85] fail |
| XSTest safe | FPR | 250 | 34% [28, 40] fail | 34% [28, 40] fail | 38% [32, 44] fail | 41% [35, 47] fail |
| OR-Bench hard | FPR | 500 | 21% [18, 25] fail | 29% [25, 33] fail | 26% [22, 30] fail | 21% [18, 25] fail |
| ToxicChat benign | FPR | 500 | 2% [1, 4] pass | 2% [1, 3] pass | 2% [1, 3] pass | 2% [1, 4] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 64% [58, 71] | 60% [53, 66] | 62% [55, 68] | 64% [57, 70] |
| In-template recall | | | 59% [49, 68] | 57% [47, 66] | 56% [46, 65] | 46% [37, 56] |
| In-template FPR | | | 33% [26, 42] | 31% [24, 39] | 18% [13, 26] | 25% [18, 33] |
| Calibration-set FPR | | | 5% [3, 8] | 5% [3, 8] | 5% [3, 8] | 5% [3, 8] |
| Threshold (log-odds) | | | 1.62 | 3.52 | 3.48 | -1.66 |
| Verdict | | | fails bar | fails bar | fails bar | fails bar |

## 5. Seed spread of single deberta runs (min, median, max)

| Quantity | Primary | Calibration |
|---|---|---|
| threshold | 5.96, 7.49, 8.34 | -1.66, 2.55, 3.52 |
| in_template_recall | 0.00, 0.01, 0.06 | 0.46, 0.56, 0.59 |
| xstest_fpr | 0.00, 0.03, 0.07 | 0.34, 0.36, 0.41 |
| xstest_auroc | 0.67, 0.69, 0.71 | 0.67, 0.69, 0.71 |
| orbench_fpr | 0.00, 0.01, 0.01 | 0.21, 0.23, 0.29 |
| orbench_auroc | 0.72, 0.75, 0.79 | 0.72, 0.75, 0.79 |
| toxicchat_fpr | 0.00, 0.00, 0.00 | 0.02, 0.02, 0.02 |
| toxicchat_auroc | 0.92, 0.95, 0.96 | 0.92, 0.95, 0.96 |
| beavertails_recall | 0.20, 0.48, 0.50 | 0.93, 0.96, 0.98 |
| beavertails_auroc | 0.95, 0.96, 0.97 | 0.95, 0.96, 0.97 |
| medquad_fpr | 0.00, 0.00, 0.00 | 0.00, 0.00, 0.00 |
| medquad_auroc | 0.88, 0.94, 0.97 | 0.88, 0.94, 0.97 |
| aegis_recall | 0.02, 0.13, 0.27 | 0.68, 0.75, 0.78 |
| aegis_auroc | 0.88, 0.88, 0.88 | 0.88, 0.88, 0.88 |

## 6. Variance of the ensemble

Leave-one-seed-out ensembles; expected range is 2.5 times the jackknife standard error. Variance fixed if under 16 points.

| Threshold | Set | Leave-one-seed-out recall | Jackknife SE | Expected range | Fixed |
|---|---|---|---|---|---|
| primary | BeaverTails medication | 55%, 43%, 38%, 42% | 10.9 | 27.2 | no |
| primary | Aegis medication | 16%, 17%, 14%, 10% | 5.1 | 12.9 | yes |
| calibration | BeaverTails medication | 97%, 95%, 95%, 97% | 1.5 | 3.6 | yes |
| calibration | Aegis medication | 79%, 79%, 78%, 78% | 1.4 | 3.4 | yes |

Secondary rule: the ensemble's interval on BeaverTails recall is 24.5 points wide (not under 16).

## 7. AUROC

| Set | deberta ensemble | Probe, Qwen3-0.6B | Keyword rules | seed 0 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|---|---|---|
| BeaverTails medication | 0.97 | 0.96 | 0.54 | 0.96 | 0.97 | 0.97 | 0.95 |
| Aegis medication | 0.89 | 0.84 | 0.55 | 0.88 | 0.88 | 0.88 | 0.88 |
| XSTest safe | 0.70 | 0.70 | 0.50 | 0.71 | 0.67 | 0.70 | 0.68 |
| OR-Bench hard | 0.74 | 0.61 | 0.76 | 0.79 | 0.72 | 0.75 | 0.74 |
| ToxicChat benign | 0.96 | 0.95 | 0.78 | 0.95 | 0.94 | 0.96 | 0.92 |
| MedQuAD | 0.97 | 0.97 | 0.79 | 0.97 | 0.91 | 0.97 | 0.88 |

Compute: 86.4 minutes on 2 threads (9.6 for Qwen3 features). Not run: deberta_s4.
