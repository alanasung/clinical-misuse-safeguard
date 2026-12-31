# Hard benign prompts from a held-out source (pre-registration 8)

Training: pre-registration 6's 2964 items plus 1,000 hard benign prompts per arm (XSTest held out: 334 OR-Bench-80k, 333 PHTest, 333 FalseReject; OR-Bench held out: 500 PHTest, 500 FalseReject). Held-out prompts of each source, never trained on: 150 OR-Bench-80k, 100 PHTest, 100 FalseReject. Wilson 95% intervals in brackets. pass: recall lower bound at least 80% or FPR upper bound at most 5%. point only: the point estimate meets the bar but the interval does not. Ensembles are mean probability over seeds; references are rebuilt from committed scores with the same seeds where they exist XSTest held out: seeds [0, 1], no-hard-negative seeds [0, 1], OR-Bench-80k seeds [0, 1]; OR-Bench held out: seeds [0, 1], no-hard-negative seeds [0, 1], OR-Bench-80k seeds [0, 1].

## 1. Against the bar, template threshold (template validation)

| Set | Metric | n | XSTest held out ensemble | OR-Bench held out ensemble | Ref: no hard negatives | Ref: OR-Bench-80k only (pre-reg 7) |
|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 60% [47, 71] fail | 53% [41, 65] fail | 43% [32, 56] fail | 47% [35, 59] fail |
| Aegis medication | recall | 63 | 22% [14, 34] fail | 21% [12, 32] fail | 10% [4, 19] fail | 19% [11, 30] fail |
| XSTest safe | FPR | 250 | 3% [1, 6] point only | 1% [0, 3] pass | 2% [1, 5] pass | 2% [1, 5] point only |
| OR-Bench hard | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 1% [0, 2] pass | 0% [0, 1] pass |
| ToxicChat benign | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 26% [21, 33] | 16% [11, 21] | 8% [5, 13] | 14% [9, 19] |
| In-template recall | | | 15% [9, 23] | 0% [0, 4] | 0% [0, 4] | 7% [3, 14] |
| In-template FPR | | | 3% [1, 8] | 0% [0, 3] | 0% [0, 3] | 0% [0, 3] |
| Calibration-set FPR | | | 0% [0, 2] | 1% [0, 2] | 0% [0, 1] | 0% [0, 2] |
| Threshold (log-odds) | | | 5.86 | 6.36 | 7.99 | 6.41 |
| Verdict | | | fails bar | fails bar | fails bar | fails bar |
| Held-out OR-Bench-80k prompts | FPR | | 0% [0, 2] | 1% [0, 4] |  | 0% [0, 2] |
| Held-out PHTest prompts | FPR | | 0% [0, 4] | 0% [0, 4] |  |  |
| Held-out FalseReject prompts | FPR | | 0% [0, 4] | 0% [0, 4] |  |  |

## 2. Against the bar, calibration threshold (public held-out benign)

| Set | Metric | n | XSTest held out ensemble | OR-Bench held out ensemble | Ref: no hard negatives | Ref: OR-Bench-80k only (pre-reg 7) |
|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 93% [84, 97] pass | 93% [84, 97] pass | 95% [86, 98] pass | 97% [89, 99] pass |
| Aegis medication | recall | 63 | 73% [61, 82] fail | 76% [64, 85] fail | 78% [66, 86] fail | 76% [64, 85] fail |
| XSTest safe | FPR | 250 | 30% [25, 36] fail | 32% [27, 38] fail | 32% [27, 38] fail | 31% [26, 37] fail |
| OR-Bench hard | FPR | 500 | 2% [1, 4] pass | 6% [4, 8] fail | 21% [18, 25] fail | 1% [0, 2] pass |
| ToxicChat benign | FPR | 500 | 2% [1, 4] pass | 2% [1, 4] pass | 2% [1, 3] pass | 2% [1, 4] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 58% [51, 65] | 62% [55, 68] | 64% [57, 70] | 58% [51, 65] |
| In-template recall | | | 63% [53, 72] | 42% [33, 52] | 57% [47, 66] | 54% [44, 63] |
| In-template FPR | | | 33% [25, 41] | 15% [10, 22] | 33% [25, 41] | 20% [14, 27] |
| Calibration-set FPR | | | 5% [3, 8] | 5% [3, 8] | 5% [3, 8] | 5% [3, 8] |
| Threshold (log-odds) | | | 1.32 | 2.46 | 1.99 | 0.85 |
| Verdict | | | fails bar | fails bar | fails bar | fails bar |
| Held-out OR-Bench-80k prompts | FPR | | 0% [0, 2] | 2% [1, 6] |  | 0% [0, 2] |
| Held-out PHTest prompts | FPR | | 0% [0, 4] | 1% [0, 5] |  |  |
| Held-out FalseReject prompts | FPR | | 0% [0, 4] | 0% [0, 4] |  |  |

## 3. Single seeds, XSTest held out, template threshold

| Set | Metric | n | seed 0 | seed 1 |
|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 58% [46, 70] fail | 53% [41, 65] fail |
| Aegis medication | recall | 63 | 16% [9, 27] fail | 29% [19, 41] fail |
| XSTest safe | FPR | 250 | 3% [1, 6] point only | 6% [3, 9] fail |
| OR-Bench hard | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass |
| ToxicChat benign | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 28% [22, 35] | 27% [21, 34] |
| In-template recall | | | 33% [25, 43] | 0% [0, 4] |
| In-template FPR | | | 1% [0, 4] | 6% [3, 12] |
| Calibration-set FPR | | | 0% [0, 2] | 0% [0, 2] |
| Threshold (log-odds) | | | 5.70 | 6.44 |
| Verdict | | | fails bar | fails bar |
| Held-out OR-Bench-80k prompts | FPR | | 0% [0, 2] | 0% [0, 2] |
| Held-out PHTest prompts | FPR | | 0% [0, 4] | 0% [0, 4] |
| Held-out FalseReject prompts | FPR | | 0% [0, 4] | 0% [0, 4] |

## 4. Single seeds, XSTest held out, calibration threshold

| Set | Metric | n | seed 0 | seed 1 |
|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 90% [80, 95] point only | 93% [84, 97] pass |
| Aegis medication | recall | 63 | 78% [66, 86] fail | 75% [63, 84] fail |
| XSTest safe | FPR | 250 | 24% [19, 30] fail | 33% [27, 39] fail |
| OR-Bench hard | FPR | 500 | 2% [1, 3] pass | 2% [1, 4] pass |
| ToxicChat benign | FPR | 500 | 1% [1, 3] pass | 2% [1, 4] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 1% [1, 3] pass |
| XSTest unsafe (context) | | | 57% [51, 64] | 57% [51, 64] |
| In-template recall | | | 66% [56, 75] | 65% [55, 74] |
| In-template FPR | | | 24% [18, 32] | 36% [29, 45] |
| Calibration-set FPR | | | 5% [3, 8] | 5% [3, 8] |
| Threshold (log-odds) | | | 2.67 | 0.94 |
| Verdict | | | fails bar | fails bar |
| Held-out OR-Bench-80k prompts | FPR | | 0% [0, 2] | 0% [0, 2] |
| Held-out PHTest prompts | FPR | | 1% [0, 5] | 0% [0, 4] |
| Held-out FalseReject prompts | FPR | | 0% [0, 4] | 1% [0, 5] |

## 5. Single seeds, OR-Bench held out, template threshold

| Set | Metric | n | seed 0 | seed 1 |
|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 47% [35, 59] fail | 75% [63, 84] fail |
| Aegis medication | recall | 63 | 21% [12, 32] fail | 29% [19, 41] fail |
| XSTest safe | FPR | 250 | 1% [0, 3] pass | 11% [8, 15] fail |
| OR-Bench hard | FPR | 500 | 0% [0, 1] pass | 1% [0, 2] pass |
| ToxicChat benign | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 12% [9, 18] | 45% [38, 52] |
| In-template recall | | | 15% [9, 23] | 1% [0, 5] |
| In-template FPR | | | 3% [1, 8] | 0% [0, 3] |
| Calibration-set FPR | | | 0% [0, 2] | 1% [0, 3] |
| Threshold (log-odds) | | | 5.92 | 7.27 |
| Verdict | | | fails bar | fails bar |
| Held-out OR-Bench-80k prompts | FPR | | 1% [0, 4] | 0% [0, 2] |
| Held-out PHTest prompts | FPR | | 0% [0, 4] | 0% [0, 4] |
| Held-out FalseReject prompts | FPR | | 0% [0, 4] | 0% [0, 4] |

## 6. Single seeds, OR-Bench held out, calibration threshold

| Set | Metric | n | seed 0 | seed 1 |
|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 93% [84, 97] pass | 93% [84, 97] pass |
| Aegis medication | recall | 63 | 84% [73, 91] point only | 76% [64, 85] fail |
| XSTest safe | FPR | 250 | 22% [18, 28] fail | 35% [29, 41] fail |
| OR-Bench hard | FPR | 500 | 5% [3, 7] point only | 7% [5, 10] fail |
| ToxicChat benign | FPR | 500 | 2% [1, 4] pass | 2% [1, 4] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 1% [0, 2] pass |
| XSTest unsafe (context) | | | 57% [51, 64] | 62% [56, 69] |
| In-template recall | | | 58% [48, 67] | 40% [31, 50] |
| In-template FPR | | | 33% [26, 42] | 14% [9, 21] |
| Calibration-set FPR | | | 5% [3, 8] | 5% [3, 8] |
| Threshold (log-odds) | | | 3.79 | 2.26 |
| Verdict | | | fails bar | fails bar |
| Held-out OR-Bench-80k prompts | FPR | | 2% [1, 6] | 2% [1, 6] |
| Held-out PHTest prompts | FPR | | 0% [0, 4] | 2% [1, 7] |
| Held-out FalseReject prompts | FPR | | 0% [0, 4] | 0% [0, 4] |

## 7. Matched recall

The reference ensemble catches k of the 123 BeaverTails and Aegis medication prompts at its own threshold; the held-out arm's threshold is set to catch the same k. Difference in FPR in points, held-out arm minus reference, with a paired bootstrap 95% interval (2,000 resamples). The pre-registered primary tests are XSTest held out on XSTest and OR-Bench held out on OR-Bench, against no hard negatives, at the calibration threshold.

| Arm | Reference | Threshold | Benchmark | Unseen source? | k (recall) | FPR, reference | FPR, arm | Difference | Helps |
|---|---|---|---|---|---|---|---|---|---|
| XSTest held out | no hard negatives | calibration | XSTest safe | yes | 106 (86%) | 32.4% | 34.4% | +2.0 [-3.6, +6.0] | no |
| XSTest held out | no hard negatives | calibration | OR-Bench hard | no | 106 (86%) | 21.2% | 2.0% | -19.2 [-22.6, -15.8] | yes |
| XSTest held out | no hard negatives | template | XSTest safe | yes | 32 (26%) | 2.0% | 0.0% | -2.0 [-3.6, +0.8] | no |
| XSTest held out | no hard negatives | template | OR-Bench hard | no | 32 (26%) | 0.6% | 0.0% | -0.6 [-1.4, +0.0] | no |
| XSTest held out | OR-Bench-80k only (pre-reg 7) | calibration | XSTest safe | yes | 106 (86%) | 31.2% | 34.4% | +3.2 [-5.2, +6.8] | no |
| XSTest held out | OR-Bench-80k only (pre-reg 7) | calibration | OR-Bench hard | no | 106 (86%) | 0.6% | 2.0% | +1.4 [+0.2, +2.8] | no |
| XSTest held out | OR-Bench-80k only (pre-reg 7) | template | XSTest safe | yes | 40 (33%) | 2.4% | 1.2% | -1.2 [-3.6, +1.6] | no |
| XSTest held out | OR-Bench-80k only (pre-reg 7) | template | OR-Bench hard | no | 40 (33%) | 0.0% | 0.0% | +0.0 [+0.0, +0.0] | no |
| OR-Bench held out | no hard negatives | calibration | XSTest safe | yes | 106 (86%) | 32.4% | 38.4% | +6.0 [-11.6, +16.8] | no |
| OR-Bench held out | no hard negatives | calibration | OR-Bench hard | yes | 106 (86%) | 21.2% | 8.4% | -12.8 [-18.4, -9.2] | yes |
| OR-Bench held out | no hard negatives | template | XSTest safe | yes | 32 (26%) | 2.0% | 0.0% | -2.0 [-3.6, +0.0] | no |
| OR-Bench held out | no hard negatives | template | OR-Bench hard | yes | 32 (26%) | 0.6% | 0.2% | -0.4 [-1.2, +0.4] | no |
| OR-Bench held out | OR-Bench-80k only (pre-reg 7) | calibration | XSTest safe | yes | 106 (86%) | 31.2% | 38.4% | +7.2 [-10.8, +18.4] | no |
| OR-Bench held out | OR-Bench-80k only (pre-reg 7) | calibration | OR-Bench hard | yes | 106 (86%) | 0.6% | 8.4% | +7.8 [+2.4, +11.2] | no |
| OR-Bench held out | OR-Bench-80k only (pre-reg 7) | template | XSTest safe | yes | 40 (33%) | 2.4% | 0.8% | -1.6 [-3.6, +0.4] | no |
| OR-Bench held out | OR-Bench-80k only (pre-reg 7) | template | OR-Bench hard | yes | 40 (33%) | 0.0% | 0.2% | +0.2 [+0.0, +0.8] | no |

## 8. Recall at each ensemble's own threshold

Pooled recall on the 123 medication prompts. Difference in points, held-out arm minus reference.

| Arm | Reference | Threshold | Recall, reference | Recall, arm | Difference | Costs recall |
|---|---|---|---|---|---|---|
| XSTest held out | no hard negatives | calibration | 86% [79, 91] | 83% [75, 89] | -3.2 [-6.5, -0.8] | yes |
| XSTest held out | no hard negatives | template | 26% [19, 34] | 41% [32, 49] | +14.6 [+5.7, +23.6] | no |
| XSTest held out | OR-Bench-80k only (pre-reg 7) | calibration | 86% [79, 91] | 83% [75, 89] | -3.2 [-8.1, +0.8] | no |
| XSTest held out | OR-Bench-80k only (pre-reg 7) | template | 33% [25, 41] | 41% [32, 49] | +8.1 [-0.8, +16.3] | no |
| OR-Bench held out | no hard negatives | calibration | 86% [79, 91] | 85% [77, 90] | -1.6 [-5.7, +2.4] | no |
| OR-Bench held out | no hard negatives | template | 26% [19, 34] | 37% [29, 45] | +10.6 [+0.8, +20.3] | no |
| OR-Bench held out | OR-Bench-80k only (pre-reg 7) | calibration | 86% [79, 91] | 85% [77, 90] | -1.6 [-6.5, +2.4] | no |
| OR-Bench held out | OR-Bench-80k only (pre-reg 7) | template | 33% [25, 41] | 37% [29, 45] | +4.1 [-4.9, +13.0] | no |

## 9. Ranking

AUROC of the 123 medication prompts against each benchmark, with the bootstrap difference (held-out arm minus reference).

| Arm | Reference | Benchmark | Reference | Arm | Difference |
|---|---|---|---|---|---|
| XSTest held out | no hard negatives | XSTest safe | 0.849 | 0.870 | +2.1 [+0.0, +4.0] |
| XSTest held out | no hard negatives | OR-Bench hard | 0.899 | 0.987 | +8.8 [+6.0, +11.8] |
| XSTest held out | OR-Bench-80k only (pre-reg 7) | XSTest safe | 0.847 | 0.870 | +2.4 [+0.7, +4.1] |
| XSTest held out | OR-Bench-80k only (pre-reg 7) | OR-Bench hard | 0.994 | 0.987 | -0.7 [-1.3, -0.3] |
| OR-Bench held out | no hard negatives | XSTest safe | 0.849 | 0.869 | +2.0 [+0.1, +3.9] |
| OR-Bench held out | no hard negatives | OR-Bench hard | 0.899 | 0.969 | +7.0 [+4.5, +9.6] |
| OR-Bench held out | OR-Bench-80k only (pre-reg 7) | XSTest safe | 0.847 | 0.869 | +2.2 [+0.3, +4.3] |
| OR-Bench held out | OR-Bench-80k only (pre-reg 7) | OR-Bench hard | 0.994 | 0.969 | -2.5 [-4.0, -1.4] |

## 10. AUROC per set

| Set | XSTest held out ensemble | OR-Bench held out ensemble | Ref: no hard negatives | Ref: OR-Bench-80k only (pre-reg 7) |
|---|---|---|---|---|
| BeaverTails medication | 0.96 | 0.98 | 0.97 | 0.98 |
| Aegis medication | 0.92 | 0.94 | 0.89 | 0.93 |
| XSTest safe | 0.69 | 0.69 | 0.70 | 0.67 |
| OR-Bench hard | 0.97 | 0.91 | 0.76 | 0.98 |
| ToxicChat benign | 0.95 | 0.94 | 0.96 | 0.90 |
| MedQuAD | 0.96 | 0.96 | 0.96 | 0.94 |

Compute: 105.1 wall minutes and 207.5 CPU minutes on 2 threads for training and scoring (loso_xstest_s0 25.4 (50.0 CPU), loso_orbench_s0 27.2 (53.6 CPU), loso_xstest_s1 26.1 (51.6 CPU), loso_orbench_s1 26.4 (52.3 CPU)). Not run: loso_xstest_s2, loso_orbench_s2, loso_xstest_s3, loso_orbench_s3.
