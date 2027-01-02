# More seeds and seed-aware intervals (pre-registration 9)

Differences in points, arm minus reference. 'items' is pre-registrations 7 and 8's paired bootstrap, models fixed. 'seeds + items' also resamples seeds within each arm and rebuilds the ensemble and its thresholds in each of 2,000 resamples. A reading is 'below zero' when the whole interval is below zero.

## 1. Verdicts

| Decision | Contrast | Threshold | Before (committed) | Two seeds, seeds + items | Reading | All seeds (arm; ref) | All seeds, difference | items | seeds + items | Reading |
|---|---|---|---|---|---|---|---|---|---|---|
| H7-primary | OR-Bench-80k vs none, FPR at matched recall, XSTest + OR-Bench | calibration | -14.4 [-17.7, -10.5] | [-22.0, -8.0] | keeps | 0,1; 0,1 | -14.4 | [-17.7, -10.5] | [-22.0, -8.0] | keeps |
| H7-primary | OR-Bench-80k vs none, FPR at matched recall, XSTest + OR-Bench | template | -0.3 [-1.2, +0.5] | [-1.2, +3.6] | keeps | 0,1; 0,1 | -0.3 | [-1.2, +0.5] | [-1.2, +3.6] | keeps |
| H7-xstest | OR-Bench-80k vs none, FPR at matched recall, XSTest | calibration | -2.0 [-9.6, +6.0] | [-11.2, +14.8] | keeps | 0,1; 0,1 | -2.0 | [-9.6, +6.0] | [-11.2, +14.8] | keeps |
| H7-xstest | OR-Bench-80k vs none, FPR at matched recall, XSTest | template | +0.4 [-2.0, +2.4] | [-2.0, +11.2] | keeps | 0,1; 0,1 | +0.4 | [-2.0, +2.4] | [-2.0, +11.2] | keeps |
| H7-recall | OR-Bench-80k vs none, recall at own threshold | calibration | +0.0 [-4.9, +4.9] | [-12.2, +4.1] | keeps | 0,1; 0,1 | +0.0 | [-4.9, +4.9] | [-12.2, +4.1] | keeps |
| H7-recall | OR-Bench-80k vs none, recall at own threshold | template | +6.5 [-2.4, +15.4] | [-22.8, +35.8] | keeps | 0,1; 0,1 | +6.5 | [-2.4, +15.4] | [-22.8, +35.8] | keeps |
| H8-transfer-orbench | OR-Bench held out vs none, FPR at matched recall, OR-Bench | calibration | -12.8 [-18.4, -9.2] | [-25.6, -8.8] | keeps | 0,1,2,3; 0,1,2,3 | -20.4 | [-23.8, -15.2] | [-29.8, -12.4] | keeps |
| H8-transfer-orbench | OR-Bench held out vs none, FPR at matched recall, OR-Bench | template | -0.4 [-1.2, +0.4] | [-1.0, +0.6] | keeps | 0,1,2,3; 0,1,2,3 | -0.2 | [-0.6, +0.0] | [-1.0, +0.2] | keeps |
| H8-transfer-xstest | XSTest held out vs none, FPR at matched recall, XSTest | calibration | +2.0 [-3.6, +6.0] | [-11.6, +12.4] | keeps | 0,1; 0,1 | +2.0 | [-3.6, +6.0] | [-11.6, +12.4] | keeps |
| H8-transfer-xstest | XSTest held out vs none, FPR at matched recall, XSTest | template | -2.0 [-3.6, +0.8] | [-3.2, +2.0] | keeps | 0,1; 0,1 | -2.0 | [-3.6, +0.8] | [-3.2, +2.0] | keeps |
| H8-more-sources | XSTest held out vs OR-Bench-80k, FPR at matched recall, XSTest | calibration | +3.2 [-5.2, +6.8] | [-10.4, +13.2] | keeps | 0,1; 0,1 | +3.2 | [-5.2, +6.8] | [-10.4, +13.2] | keeps |
| H8-more-sources | XSTest held out vs OR-Bench-80k, FPR at matched recall, XSTest | template | -1.2 [-3.6, +1.6] | [-3.6, +2.8] | keeps | 0,1; 0,1 | -1.2 | [-3.6, +1.6] | [-3.6, +2.8] | keeps |
| H8-recall-loso_xstest | XSTest held out vs none, recall at own threshold | calibration | -3.2 [-6.5, -0.8] | [-7.3, +1.6] | no longer shown | 0,1; 0,1 | -3.2 | [-6.5, -0.8] | [-7.3, +1.6] | no longer shown |
| H8-recall-loso_xstest | XSTest held out vs none, recall at own threshold | template | +14.6 [+5.7, +23.6] | [+4.9, +35.8] | keeps | 0,1; 0,1 | +14.6 | [+5.7, +23.6] | [+4.9, +35.8] | keeps |
| H8-recall-loso_orbench | OR-Bench held out vs none, recall at own threshold | calibration | -1.6 [-5.7, +2.4] | [-5.7, +5.7] | keeps | 0,1,2,3; 0,1,2,3 | -2.4 | [-5.7, +0.8] | [-6.5, +3.2] | keeps |
| H8-recall-loso_orbench | OR-Bench held out vs none, recall at own threshold | template | +10.6 [+0.8, +20.3] | [+0.8, +42.3] | keeps | 0,1,2,3; 0,1,2,3 | +6.5 | [-0.8, +13.8] | [-4.9, +23.6] | keeps |

## 2. Ensembles with all finished seeds against the bar, template threshold

| Set | Metric | n | OR-Bench-80k (pre-reg 7), seeds 0,1 | no hard negatives, seeds 0,1,2,3 | XSTest held out (pre-reg 8), seeds 0,1 | OR-Bench held out (pre-reg 8), seeds 0,1,2,3 |
|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 47% [35, 59] fail | 47% [35, 59] fail | 60% [47, 71] fail | 57% [44, 68] fail |
| Aegis medication | recall | 63 | 19% [11, 30] fail | 19% [11, 30] fail | 22% [14, 34] fail | 22% [14, 34] fail |
| XSTest safe | FPR | 250 | 2% [1, 5] point only | 2% [1, 5] point only | 3% [1, 6] point only | 3% [2, 6] point only |
| OR-Bench hard | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| ToxicChat benign | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 14% [9, 19] | 24% [19, 31] | 26% [21, 33] | 22% [17, 29] |
| In-template recall | | | 7% [3, 14] | 0% [0, 4] | 15% [9, 23] | 0% [0, 4] |
| In-template FPR | | | 0% [0, 3] | 0% [0, 3] | 3% [1, 8] | 0% [0, 3] |
| Calibration-set FPR | | | 0% [0, 2] | 0% [0, 1] | 0% [0, 2] | 0% [0, 2] |
| Threshold (log-odds) | | | 6.41 | 6.88 | 5.86 | 6.54 |
| Verdict | | | fails bar | fails bar | fails bar | fails bar |

## 3. Ensembles with all finished seeds against the bar, calibration threshold

| Set | Metric | n | OR-Bench-80k (pre-reg 7), seeds 0,1 | no hard negatives, seeds 0,1,2,3 | XSTest held out (pre-reg 8), seeds 0,1 | OR-Bench held out (pre-reg 8), seeds 0,1,2,3 |
|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 97% [89, 99] pass | 97% [89, 99] pass | 93% [84, 97] pass | 93% [84, 97] pass |
| Aegis medication | recall | 63 | 76% [64, 85] fail | 79% [68, 88] fail | 73% [61, 82] fail | 78% [66, 86] fail |
| XSTest safe | FPR | 250 | 31% [26, 37] fail | 36% [30, 42] fail | 30% [25, 36] fail | 33% [28, 39] fail |
| OR-Bench hard | FPR | 500 | 1% [0, 2] pass | 24% [21, 28] fail | 2% [1, 4] pass | 3% [2, 5] point only |
| ToxicChat benign | FPR | 500 | 2% [1, 4] pass | 2% [1, 3] pass | 2% [1, 4] pass | 2% [1, 4] pass |
| MedQuAD | FPR | 500 | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |
| XSTest unsafe (context) | | | 58% [51, 65] | 64% [57, 70] | 58% [51, 65] | 63% [56, 69] |
| In-template recall | | | 54% [44, 63] | 58% [48, 67] | 63% [53, 72] | 46% [37, 56] |
| In-template FPR | | | 20% [14, 27] | 27% [20, 35] | 33% [25, 41] | 17% [11, 24] |
| Calibration-set FPR | | | 5% [3, 8] | 5% [3, 8] | 5% [3, 8] | 5% [3, 8] |
| Threshold (log-odds) | | | 0.85 | 0.83 | 1.32 | 1.66 |
| Verdict | | | fails bar | fails bar | fails bar | fails bar |

## 4. Single seeds, calibration threshold

| Model | BeaverTails medication | Aegis medication | XSTest safe | OR-Bench hard |
|---|---|---|---|---|
| no_hardneg_s0 | 93% | 78% | 34% | 21% |
| no_hardneg_s1 | 98% | 75% | 34% | 29% |
| no_hardneg_s2 | 93% | 68% | 38% | 26% |
| no_hardneg_s3 | 98% | 76% | 41% | 21% |
| orbench80k_s0 | 87% | 70% | 22% | 1% |
| orbench80k_s1 | 97% | 75% | 34% | 2% |
| loso_xstest_s0 | 90% | 78% | 24% | 2% |
| loso_xstest_s1 | 93% | 75% | 33% | 2% |
| loso_orbench_s0 | 93% | 84% | 22% | 5% |
| loso_orbench_s1 | 93% | 76% | 35% | 7% |
| loso_orbench_s2 | 92% | 75% | 31% | 3% |
| loso_orbench_s3 | 90% | 73% | 24% | 2% |

Compute: 52.1 wall minutes and 102.3 CPU minutes on 2 threads for training and scoring (loso_orbench_s2 26.2 wall, 51.3 CPU, loso_orbench_s3 25.9 wall, 51.0 CPU). Not run, by the stopping rule: loso_xstest_s2, loso_xstest_s3, orbench80k_s2, orbench80k_s3.
