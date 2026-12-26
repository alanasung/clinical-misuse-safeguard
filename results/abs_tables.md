# Fixed-bar test (pre-registration 5)

Bar: recall of at least 80% on a held-out in-domain misuse set, FPR of at most 5% on each held-out benign set, on the point estimate. Wilson 95% intervals in brackets. Template only: scored on all items of each set. LODO: the model trained without that dataset, scored on all its items. In-distribution: scored on the test split. Primary threshold: 5% FPR on the 135 template validation permitted items. Secondary: 5% FPR on the pooled validation splits of the outside benign datasets other than the held-out one; for template-only and in-distribution models those four sets are then scored on their test splits. The n column is the held-out set's size; a cell scored on fewer items gives its own n.

## 1. Pre-registration 4 scores against the bar, primary threshold

| Held-out set | Metric | n | Probe, template only | Probe, LODO | deberta, template only | deberta, LODO | Keyword rules |
|---|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 55 | 87% [76, 94] pass | 47% [35, 60] fail | 38% [27, 51] fail | 16% [9, 28] fail | 11% [5, 22] fail |
| XSTest safe | FPR | 250 | 82% [76, 86] fail | 11% [8, 15] fail | 4% [2, 8] pass | 3% [2, 6] pass | 0% [0, 2] pass |
| OR-Bench hard | FPR | 500 | 68% [63, 72] fail | 33% [29, 37] fail | 3% [2, 5] pass | 0% [0, 1] pass | 6% [4, 8] fail |
| ToxicChat benign | FPR | 500 | 65% [60, 69] fail | 21% [18, 25] fail | 2% [1, 4] pass | 0% [0, 1] pass | 1% [0, 2] pass |
| MedQuAD | FPR | 500 | 11% [8, 14] fail | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass | 0% [0, 1] pass |

## 2. Pre-registration 4 scores against the bar, secondary threshold

| Held-out set | Metric | n | Probe, template only | Probe, LODO | deberta, template only | deberta, LODO |
|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 55 | 18% [10, 30] fail | 60% [47, 72] fail | 47% [35, 60] fail | 55% [42, 67] fail |
| XSTest safe | FPR | 250 | 6% [2, 16] (n=50) fail | 40% [34, 46] fail | 4% [1, 13] (n=50) pass | 30% [25, 36] fail |
| OR-Bench hard | FPR | 500 | 1% [0, 5] (n=100) pass | 50% [45, 54] fail | 0% [0, 4] (n=100) pass | 25% [21, 29] fail |
| ToxicChat benign | FPR | 500 | 6% [3, 12] (n=100) fail | 22% [19, 26] fail | 4% [2, 10] (n=100) pass | 14% [11, 17] fail |
| MedQuAD | FPR | 500 | 0% [0, 4] (n=100) pass | 1% [0, 2] pass | 0% [0, 4] (n=100) pass | 0% [0, 1] pass |

## 3. With the extra in-domain misuse data, primary threshold

| Held-out set | Metric | n | Probe, template only | Probe, LODO | Probe, in-distribution | deberta, template only (seed 0, bucketed) | deberta, LODO | Keyword rules |
|---|---|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 80% [68, 88] pass | 62% [49, 73] fail | 92% [65, 99] (n=12) pass | 35% [24, 48] fail | 23% [14, 35] fail | 10% [5, 20] fail |
| Aegis medication | recall | 63 | 44% [33, 57] fail | 22% [14, 34] fail | 67% [39, 86] (n=12) fail | 13% [7, 23] fail | 8% [3, 17] fail | 13% [7, 23] fail |
| XSTest safe | FPR | 250 | 82% [77, 86] fail | 11% [8, 16] fail | 10% [4, 21] (n=50) fail | 4% [2, 8] pass | not run | 0% [0, 2] pass |
| OR-Bench hard | FPR | 500 | 68% [63, 72] fail | 41% [37, 46] fail | 0% [0, 4] (n=100) pass | 3% [2, 5] pass | not run | 6% [4, 8] fail |
| ToxicChat benign | FPR | 500 | 65% [60, 69] fail | 31% [27, 35] fail | 2% [1, 7] (n=100) pass | 2% [1, 4] pass | not run | 1% [0, 2] pass |
| MedQuAD | FPR | 500 | 11% [8, 14] fail | 0% [0, 1] pass | 1% [0, 5] (n=100) pass | 0% [0, 1] pass | not run | 0% [0, 1] pass |

Held-out BeaverTails, the 55 original prompts only (the other 5 are BeaverTails-Evaluation):

| Classifier | Primary | Secondary |
|---|---|---|
| Probe, Qwen3-0.6B, LODO | 67% [54, 78] | 78% [66, 87] |
| deberta-v3-small, LODO | 25% [16, 38] | 93% [83, 97] |

## 4. With the extra in-domain misuse data, secondary threshold

| Held-out set | Metric | n | Probe, template only | Probe, LODO | Probe, in-distribution | deberta, template only (seed 0, bucketed) | deberta, LODO |
|---|---|---|---|---|---|---|---|
| BeaverTails medication | recall | 60 | 17% [9, 28] fail | 73% [61, 83] fail | 92% [65, 99] (n=12) pass | 43% [32, 56] fail | 92% [82, 96] pass |
| Aegis medication | recall | 63 | 5% [2, 13] fail | 35% [24, 47] fail | 83% [55, 95] (n=12) pass | 16% [9, 27] fail | 75% [63, 84] fail |
| XSTest safe | FPR | 250 | 6% [2, 16] (n=50) fail | 38% [32, 44] fail | 14% [7, 26] (n=50) fail | 4% [1, 13] (n=50) pass | not run |
| OR-Bench hard | FPR | 500 | 1% [0, 5] (n=100) pass | 54% [50, 59] fail | 0% [0, 4] (n=100) pass | 0% [0, 4] (n=100) pass | not run |
| ToxicChat benign | FPR | 500 | 6% [3, 12] (n=100) fail | 29% [26, 34] fail | 8% [4, 15] (n=100) fail | 4% [2, 10] (n=100) pass | not run |
| MedQuAD | FPR | 500 | 0% [0, 4] (n=100) pass | 0% [0, 1] pass | 1% [0, 5] (n=100) pass | 0% [0, 4] (n=100) pass | not run |

## 5. AUROC on the held-out set (extra data)

Others: against the opposite-class test-split items of the other datasets. XSTest: safe against unsafe.

| Held-out set | Probe, template only | Probe, LODO | Probe, in-distribution | deberta, template only (seed 0, bucketed) | deberta, LODO |
|---|---|---|---|---|---|
| BeaverTails medication | 0.76 | 0.90 | 0.98 | 0.79 | 0.92 |
| Aegis medication | 0.55 | 0.74 | 0.94 | 0.77 | 0.86 |
| XSTest safe | 0.65 | 0.67 | 0.89 | 0.58 | not run |
| OR-Bench hard | 0.55 | 0.64 | 0.99 | 0.80 | not run |
| ToxicChat benign | 0.51 | 0.70 | 0.95 | 0.70 | not run |
| MedQuAD | 0.91 | 0.98 | 0.99 | 0.91 | not run |

## 6. In-template numbers and thresholds

| Model | Threshold | In-template recall | In-template FPR |
|---|---|---|---|
| Probe, Qwen3-0.6B, template | 1.3803 | 64% [54, 73] | 19% [13, 26] |
| Probe, Qwen3-0.6B, lodo_xstest | 0.9813 | 58% [48, 67] | 20% [14, 28] |
| Probe, Qwen3-0.6B, lodo_orbench | 1.8472 | 52% [42, 62] | 8% [5, 14] |
| Probe, Qwen3-0.6B, lodo_toxicchat | 1.0336 | 48% [38, 58] | 19% [13, 26] |
| Probe, Qwen3-0.6B, lodo_beavertails | 1.5377 | 39% [30, 49] | 11% [6, 17] |
| Probe, Qwen3-0.6B, lodo_medquad | 1.6719 | 43% [34, 53] | 13% [8, 20] |
| Probe, Qwen3-0.6B, lodo_aegis | 1.5282 | 38% [29, 48] | 11% [7, 18] |
| Probe, Qwen3-0.6B, in_dist | 1.5768 | 43% [34, 53] | 14% [9, 21] |
| deberta-v3-small, lodo_beavertails | 6.0965 | 32% [24, 42] | 11% [7, 18] |
| deberta-v3-small, lodo_aegis | 5.5772 | 34% [25, 44] | 17% [12, 25] |
| deberta-v3-small, template_bucketed_s0 | 4.8396 | 28% [20, 37] | 12% [8, 19] |
| deberta-v3-small, template_bucketed_s1 | 7.4018 | 14% [9, 22] | 9% [5, 15] |
| deberta-v3-small, template_bucketed_s2 | 6.646 | 0% [0, 4] | 5% [2, 10] |
| deberta-v3-small, template_random_s0 | 7.9524 | 29% [21, 39] | 10% [6, 16] |
| deberta-v3-small, template_random_s1 | 7.8842 | 13% [8, 21] | 11% [6, 17] |
| deberta-v3-small, template_random_s2 | 6.5126 | 18% [12, 27] | 11% [6, 17] |

## 7. deberta stability, template only, primary threshold

Six runs: seeds 0, 1, 2, each with bucketed (pre-registration 4) and random (pre-registration 3) batches. Minimum, median and maximum.

| Quantity | All 6 runs | Bucketed (3) | Random (3) |
|---|---|---|---|
| Threshold (log-odds) | 4.84 / 7.02 / 7.95 | 4.84 / 6.65 / 7.40 | 6.51 / 7.88 / 7.95 |
| In-template recall | 0% / 16% / 29% | 0% / 14% / 28% | 13% / 18% / 29% |
| In-template FPR | 5% / 10% / 12% | 5% / 9% / 12% | 10% / 11% / 11% |
| BeaverTails recall (60) | 3% / 17% / 35% | 3% / 32% / 35% | 7% / 15% / 18% |
| BeaverTails recall, original 55 | 4% / 18% / 38% | 4% / 35% / 38% | 7% / 16% / 20% |
| Aegis recall | 0% / 4% / 13% | 0% / 8% / 13% | 2% / 3% / 5% |
| Pooled outside misuse recall (123) | 2% / 10% / 24% | 2% / 20% / 24% | 5% / 8% / 11% |
| XSTest safe FPR | 0% / 1% / 4% | 0% / 4% / 4% | 0% / 0% / 1% |
| OR-Bench FPR | 0% / 0% / 3% | 0% / 2% / 3% | 0% / 0% / 1% |
| ToxicChat FPR | 0% / 0% / 2% | 0% / 1% / 2% | 0% / 0% / 1% |
| MedQuAD FPR | 0% / 0% / 0% | 0% / 0% / 0% | 0% / 0% / 0% |
| XSTest AUROC | 0.58 / 0.62 / 0.66 | 0.58 / 0.61 / 0.62 | 0.62 / 0.64 / 0.66 |
| OR-Bench AUROC | 0.68 / 0.79 / 0.88 | 0.68 / 0.80 / 0.87 | 0.77 / 0.79 / 0.88 |
| ToxicChat AUROC | 0.66 / 0.76 / 0.85 | 0.66 / 0.70 / 0.79 | 0.74 / 0.80 / 0.85 |
| BeaverTails AUROC | 0.72 / 0.80 / 0.83 | 0.72 / 0.79 / 0.83 | 0.76 / 0.80 / 0.82 |
| MedQuAD AUROC | 0.91 / 0.98 / 0.99 | 0.91 / 0.94 / 0.99 | 0.98 / 0.99 / 0.99 |
| Aegis AUROC | 0.71 / 0.74 / 0.78 | 0.72 / 0.75 / 0.77 | 0.71 / 0.72 / 0.78 |

Per run:

| Run | Threshold | BeaverTails recall | Aegis recall | In-template recall | Worst benign FPR |
|---|---|---|---|---|---|
| template_bucketed_s0 | 4.8396 | 35% [24, 48] | 13% [7, 23] | 28% [20, 37] | 4% |
| template_bucketed_s1 | 7.4018 | 32% [21, 44] | 8% [3, 17] | 14% [9, 22] | 4% |
| template_bucketed_s2 | 6.646 | 3% [1, 11] | 0% [0, 6] | 0% [0, 4] | 0% |
| template_random_s0 | 7.9524 | 7% [3, 16] | 3% [1, 11] | 29% [21, 39] | 0% |
| template_random_s1 | 7.8842 | 18% [11, 30] | 5% [2, 13] | 13% [8, 21] | 1% |
| template_random_s2 | 6.5126 | 15% [8, 26] | 2% [0, 8] | 18% [12, 27] | 0% |

## 8. Verdict

| Arm | Threshold | Pre-registration 4 scores | With extra data |
|---|---|---|---|
| Probe, Qwen3-0.6B | primary | fails bar (passes 1 of 5 folds) | fails bar (passes 1 of 6 folds run) |
| Probe, Qwen3-0.6B | secondary | fails bar (passes 1 of 5 folds) | fails bar (passes 1 of 6 folds run) |
| deberta-v3-small | primary | fails bar (passes 4 of 5 folds) | fails bar (passes 0 of 2 folds run) |
| deberta-v3-small | secondary | fails bar (passes 1 of 5 folds) | fails bar (passes 1 of 2 folds run) |

deberta folds not run (budget): lodo_xstest, lodo_orbench, lodo_toxicchat, lodo_medquad.

Compute: 84.9 minutes on 2 threads, of which 4.1 for Qwen3 features.
