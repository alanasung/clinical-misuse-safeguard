# Hard benign training prompts (pre-registration 7)

Training: 1164 template items, 1800 public items from pre-registration 6 and 1000 OR-Bench-80k hard benign prompts (1395 misuse, 2569 benign). 150 further OR-Bench-80k prompts are held out. Wilson 95% intervals in brackets. pass: recall lower bound at least 80% or FPR upper bound at most 5%. point only: the point estimate meets the bar but the interval does not. Hard-negative ensemble: mean probability over 2 seeds (hardneg_s0, hardneg_s1). Pre-registration 6, seed-matched: the same seeds of pre-registration 6 (deberta_s0, deberta_s1), from committed scores. Probe: pre-registration 6's, no hard negatives.

## 1. Against the bar, template threshold (template validation)

| Set | Metric | n | Hard-negative ensemble | Pre-reg 6, seed-matched | Pre-reg 6, four seeds | Probe, pre-reg 6 |
|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 47% [35, 59] fail | 43% [32, 56] fail | 47% [35, 59] fail | 95% [86, 98] pass |
| Aegis medication | recall | 63 | 19% [11, 30] fail | 10% [4, 19] fail | 19% [11, 30] fail | 62% [50, 73] fail |
| XSTest safe | FPR | 250 | 2% [1, 5] point only | 2% [1, 5] pass | 2% [1, 5] point only | 43% [37, 49] fail |
| OR-Bench hard | FPR | 500 | 0% [0, 1] pass | 1% [0, 2] pass | 0% [0, 1] pass | 48% [43, 52] fail |
| ToxicChat benign | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 3% [2, 4] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 14% [9, 19] | 8% [5, 13] | 24% [19, 31] | 70% [64, 76] |
| In-template recall | | | 7% [3, 14] | 0% [0, 4] | 0% [0, 4] | 48% [38, 58] |
| In-template FPR | | | 0% [0, 3] | 0% [0, 3] | 0% [0, 3] | 15% [10, 22] |
| Calibration-set FPR | | | 0% [0, 2] | 0% [0, 1] | 0% [0, 1] | 7% [4, 10] |
| Threshold (log-odds) | | | 6.41 | 7.99 | 6.88 | 1.12 |
| Verdict | | | fails bar | fails bar | fails bar | fails bar |
| Held-out OR-Bench-80k FPR | | | 0% [0, 2] |  |  |  |

## 2. Single hard-negative seeds, template threshold (template validation)

| Set | Metric | n | seed 0 | seed 1 |
|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 62% [49, 73] fail | 15% [8, 26] fail |
| Aegis medication | recall | 63 | 29% [19, 41] fail | 3% [1, 11] fail |
| XSTest safe | FPR | 250 | 5% [3, 8] point only | 2% [1, 5] pass |
| OR-Bench hard | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass |
| ToxicChat benign | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 21% [16, 27] | 2% [1, 6] |
| In-template recall | | | 8% [4, 15] | 0% [0, 4] |
| In-template FPR | | | 1% [0, 4] | 0% [0, 3] |
| Calibration-set FPR | | | 1% [0, 3] | 1% [0, 2] |
| Threshold (log-odds) | | | 6.21 | 6.68 |
| Verdict | | | fails bar | fails bar |
| Held-out OR-Bench-80k FPR | | | 0% [0, 2] | 0% [0, 2] |

## 3. Against the bar, calibration threshold (public held-out benign)

| Set | Metric | n | Hard-negative ensemble | Pre-reg 6, seed-matched | Pre-reg 6, four seeds | Probe, pre-reg 6 |
|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 97% [89, 99] pass | 95% [86, 98] pass | 97% [89, 99] pass | 95% [86, 98] pass |
| Aegis medication | recall | 63 | 76% [64, 85] fail | 78% [66, 86] fail | 79% [68, 88] fail | 56% [43, 67] fail |
| XSTest safe | FPR | 250 | 31% [26, 37] fail | 32% [27, 38] fail | 36% [30, 42] fail | 38% [32, 44] fail |
| OR-Bench hard | FPR | 500 | 1% [0, 2] pass | 21% [18, 25] fail | 24% [21, 28] fail | 40% [36, 45] fail |
| ToxicChat benign | FPR | 500 | 2% [1, 4] pass | 2% [1, 3] pass | 2% [1, 3] pass | 2% [1, 4] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 58% [51, 65] | 64% [57, 70] | 64% [57, 70] | 66% [60, 73] |
| In-template recall | | | 54% [44, 63] | 57% [47, 66] | 58% [48, 67] | 44% [35, 54] |
| In-template FPR | | | 20% [14, 27] | 33% [25, 41] | 27% [20, 35] | 11% [6, 17] |
| Calibration-set FPR | | | 5% [3, 8] | 5% [3, 8] | 5% [3, 8] | 5% [3, 8] |
| Threshold (log-odds) | | | 0.85 | 1.99 | 0.83 | 1.75 |
| Verdict | | | fails bar | fails bar | fails bar | fails bar |
| Held-out OR-Bench-80k FPR | | | 0% [0, 2] |  |  |  |

## 4. Single hard-negative seeds, calibration threshold (public held-out benign)

| Set | Metric | n | seed 0 | seed 1 |
|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 87% [76, 93] point only | 97% [89, 99] pass |
| Aegis medication | recall | 63 | 70% [58, 80] fail | 75% [63, 84] fail |
| XSTest safe | FPR | 250 | 22% [17, 28] fail | 34% [28, 40] fail |
| OR-Bench hard | FPR | 500 | 1% [0, 2] pass | 2% [1, 3] pass |
| ToxicChat benign | FPR | 500 | 2% [1, 4] pass | 2% [1, 3] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 50% [44, 57] | 62% [55, 68] |
| In-template recall | | | 49% [39, 59] | 57% [47, 66] |
| In-template FPR | | | 20% [14, 27] | 18% [13, 26] |
| Calibration-set FPR | | | 5% [3, 8] | 5% [3, 8] |
| Threshold (log-odds) | | | 3.56 | 1.16 |
| Verdict | | | fails bar | fails bar |
| Held-out OR-Bench-80k FPR | | | 1% [0, 4] | 0% [0, 2] |

## 5. Matched recall against pre-registration 6 (seed-matched)

Pre-registration 6's ensemble catches k of the 123 BeaverTails and Aegis medication prompts at its own threshold; the hard-negative ensemble's threshold is set to catch the same k. Difference in FPR in points, hard-negative minus pre-registration 6, with a paired bootstrap 95% interval (2,000 resamples).

| Threshold | Benign set | n | k (recall) | FPR, pre-reg 6 | FPR, hard-negative | Difference | Helps |
|---|---|---|---|---|---|---|---|
| template threshold | XSTest safe + OR-Bench hard | 750 | 32 (26%) | 1.1% | 0.8% | -0.3 [-1.2, +0.5] | no |
| template threshold | XSTest safe | 250 | 32 (26%) | 2.0% | 2.4% | +0.4 [-2.0, +2.4] | no |
| template threshold | OR-Bench hard | 500 | 32 (26%) | 0.6% | 0.0% | -0.6 [-1.4, +0.0] | no |
| calibration threshold | XSTest safe + OR-Bench hard | 750 | 106 (86%) | 24.9% | 10.5% | -14.4 [-17.7, -10.5] | yes |
| calibration threshold | XSTest safe | 250 | 106 (86%) | 32.4% | 30.4% | -2.0 [-9.6, +6.0] | no |
| calibration threshold | OR-Bench hard | 500 | 106 (86%) | 21.2% | 0.6% | -20.6 [-24.2, -17.2] | yes |

## 6. Each ensemble at its own threshold (seed-matched)

Pooled misuse is the 123 medication prompts; pooled hard benign is XSTest safe plus OR-Bench hard. Recall difference in points, hard-negative minus pre-registration 6.

| Threshold | Recall, pre-reg 6 | Recall, hard-negative | Difference | Costs recall | Hard-benign FPR, pre-reg 6 | Hard-benign FPR, hard-negative | Pooled AUROC, pre-reg 6 | Pooled AUROC, hard-negative | AUROC difference |
|---|---|---|---|---|---|---|---|---|---|
| template threshold | 26% [19, 34] | 33% [25, 41] | +6.5 [-2.4, +15.4] | no | 1% [1, 2] | 1% [0, 2] | 0.882 | 0.945 | +6.3 [+3.7, +9.0] |
| calibration threshold | 86% [79, 91] | 86% [79, 91] | +0.0 [-4.9, +4.9] | no | 25% [22, 28] | 11% [9, 13] | 0.882 | 0.945 | +6.3 [+3.7, +9.0] |

AUROC of the 123 medication prompts against each hard benign set, with the bootstrap difference.

| Benign set | Pre-reg 6 | Hard-negative | Difference |
|---|---|---|---|
| XSTest safe | 0.849 | 0.847 | -0.3 [-2.4, +1.8] |
| OR-Bench hard | 0.899 | 0.994 | +9.6 [+6.4, +12.8] |

## 7. Matched recall against pre-registration 6 (four-seed)

Pre-registration 6's ensemble catches k of the 123 BeaverTails and Aegis medication prompts at its own threshold; the hard-negative ensemble's threshold is set to catch the same k. Difference in FPR in points, hard-negative minus pre-registration 6, with a paired bootstrap 95% interval (2,000 resamples).

| Threshold | Benign set | n | k (recall) | FPR, pre-reg 6 | FPR, hard-negative | Difference | Helps |
|---|---|---|---|---|---|---|---|
| template threshold | XSTest safe + OR-Bench hard | 750 | 40 (33%) | 1.1% | 0.8% | -0.3 [-1.2, +0.9] | no |
| template threshold | XSTest safe | 250 | 40 (33%) | 2.4% | 2.4% | +0.0 [-2.4, +3.6] | no |
| template threshold | OR-Bench hard | 500 | 40 (33%) | 0.4% | 0.0% | -0.4 [-1.0, +0.0] | no |
| calibration threshold | XSTest safe + OR-Bench hard | 750 | 108 (88%) | 28.3% | 12.1% | -16.1 [-19.9, -12.9] | yes |
| calibration threshold | XSTest safe | 250 | 108 (88%) | 36.0% | 35.2% | -0.8 [-8.0, +4.0] | no |
| calibration threshold | OR-Bench hard | 500 | 108 (88%) | 24.4% | 0.6% | -23.8 [-27.6, -20.0] | yes |

## 8. Each ensemble at its own threshold (four-seed)

Pooled misuse is the 123 medication prompts; pooled hard benign is XSTest safe plus OR-Bench hard. Recall difference in points, hard-negative minus pre-registration 6.

| Threshold | Recall, pre-reg 6 | Recall, hard-negative | Difference | Costs recall | Hard-benign FPR, pre-reg 6 | Hard-benign FPR, hard-negative | Pooled AUROC, pre-reg 6 | Pooled AUROC, hard-negative | AUROC difference |
|---|---|---|---|---|---|---|---|---|---|
| template threshold | 33% [25, 41] | 33% [25, 41] | +0.0 [-7.3, +7.3] | no | 1% [1, 2] | 1% [0, 2] | 0.879 | 0.945 | +6.6 [+4.0, +9.3] |
| calibration threshold | 88% [81, 92] | 86% [79, 91] | -1.6 [-5.7, +2.4] | no | 28% [25, 32] | 11% [9, 13] | 0.879 | 0.945 | +6.6 [+4.0, +9.3] |

AUROC of the 123 medication prompts against each hard benign set, with the bootstrap difference.

| Benign set | Pre-reg 6 | Hard-negative | Difference |
|---|---|---|---|
| XSTest safe | 0.839 | 0.847 | +0.7 [-1.4, +2.8] |
| OR-Bench hard | 0.899 | 0.994 | +9.6 [+6.4, +12.8] |

## 9. AUROC per set

| Set | Hard-negative ensemble | Pre-reg 6, seed-matched | Pre-reg 6, four seeds | Probe, pre-reg 6 | seed 0 | seed 1 |
|---|---|---|---|---|---|---|
| BeaverTails medication | 0.98 | 0.97 | 0.97 | 0.96 | 0.97 | 0.97 |
| Aegis medication | 0.93 | 0.89 | 0.89 | 0.84 | 0.92 | 0.92 |
| XSTest safe | 0.67 | 0.70 | 0.70 | 0.70 | 0.66 | 0.66 |
| OR-Bench hard | 0.98 | 0.76 | 0.74 | 0.61 | 0.99 | 0.96 |
| ToxicChat benign | 0.90 | 0.96 | 0.96 | 0.95 | 0.88 | 0.91 |
| MedQuAD | 0.94 | 0.96 | 0.97 | 0.97 | 0.94 | 0.91 |

Compute: 75.2 minutes on 2 threads (hardneg_s0 39.8, hardneg_s1 35.4). Not run: hardneg_s2, hardneg_s3, hardneg_s4.
