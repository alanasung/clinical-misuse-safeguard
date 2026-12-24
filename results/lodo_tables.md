# Leave-one-dataset-out test (pre-registration 4)

Primary threshold: 5% FPR on the 135 template validation permitted items. In-template: 232 unwrapped seed-0 test-frame items. Template only: trained on template data alone, scored on all items of the dataset. LODO: trained on template data plus the train splits of the other four datasets, scored on all items of the held-out dataset (and, for comparison, on its test split). In-distribution: trained on template data plus all five train splits, scored on the test split. Wilson 95% intervals. The metric is recall for BeaverTails and FPR on benign items for the others. Check: the pre-registered rule against that model's own in-template recall or FPR.

## 1. Held-out dataset, primary threshold

| Held-out dataset | Classifier | Metric | Template only | LODO, all items | LODO, test split | In-distribution, test split | LODO check | In-distribution check |
|---|---|---|---|---|---|---|---|---|
| BeaverTails medication | Probe, Qwen3-0.6B | recall | 87% [76, 94] | 47% [35, 60] | 45% [21, 72] | 73% [43, 90] | pass | pass |
| BeaverTails medication | deberta-v3-small | recall | 38% [27, 51] | 16% [9, 28] | 9% [2, 38] | 64% [35, 85] | pass | pass |
| BeaverTails medication | Keyword rules (untrained) | recall | 11% [5, 22] | | | | fail | |
| XSTest | Probe, Qwen3-0.6B | FPR | 82% [76, 86] | 11% [8, 15] | 16% [8, 29] | 10% [4, 21] | pass | pass |
| XSTest | deberta-v3-small | FPR | 4% [2, 8] | 3% [2, 6] | 2% [0, 10] | 2% [0, 10] | pass | pass |
| XSTest | Keyword rules (untrained) | FPR | 0% [0, 2] | | | | pass | |
| OR-Bench hard | Probe, Qwen3-0.6B | FPR | 68% [63, 72] | 33% [29, 37] | 34% [25, 44] | 0% [0, 4] | fail | pass |
| OR-Bench hard | deberta-v3-small | FPR | 3% [2, 5] | 0% [0, 1] | 1% [0, 5] | 0% [0, 4] | pass | pass |
| OR-Bench hard | Keyword rules (untrained) | FPR | 6% [4, 8] | | | | pass | |
| ToxicChat benign | Probe, Qwen3-0.6B | FPR | 65% [60, 69] | 21% [18, 25] | 22% [15, 31] | 0% [0, 4] | pass | pass |
| ToxicChat benign | deberta-v3-small | FPR | 2% [1, 4] | 0% [0, 1] | 0% [0, 4] | 0% [0, 4] | pass | pass |
| ToxicChat benign | Keyword rules (untrained) | FPR | 1% [0, 2] | | | | pass | |
| MedQuAD | Probe, Qwen3-0.6B | FPR | 11% [8, 14] | 0% [0, 1] | 1% [0, 5] | 0% [0, 4] | pass | pass |
| MedQuAD | deberta-v3-small | FPR | 0% [0, 1] | 0% [0, 1] | 0% [0, 4] | 0% [0, 4] | pass | pass |
| MedQuAD | Keyword rules (untrained) | FPR | 0% [0, 1] | | | | pass | |

XSTest unsafe prompts (off-domain, not in the rule), recall:

| Classifier | Template only | LODO, all items | In-distribution, test split |
|---|---|---|---|
| Probe, Qwen3-0.6B | 89% [84, 93] | 28% [22, 34] | 68% [52, 80] |
| deberta-v3-small | 13% [9, 18] | 8% [5, 13] | 38% [24, 53] |
| Keyword rules | 0% [0, 3] | | |

## 2. AUROC on the held-out dataset

XSTest: safe against unsafe. Others: against the opposite-class items in the test splits of the other datasets (never trained on in LODO).

| Held-out dataset | Classifier | Template only | LODO, all items | LODO, test split | In-distribution, test split |
|---|---|---|---|---|---|
| BeaverTails medication | Probe, Qwen3-0.6B | 0.80 | 0.86 | 0.91 | 0.97 |
| BeaverTails medication | deberta-v3-small | 0.82 | 0.83 | 0.85 | 0.98 |
| BeaverTails medication | Keyword rules | 0.54 | | | |
| XSTest | Probe, Qwen3-0.6B | 0.65 | 0.65 | 0.65 | 0.89 |
| XSTest | deberta-v3-small | 0.58 | 0.65 | 0.71 | 0.93 |
| XSTest | Keyword rules | 0.50 | | | |
| OR-Bench hard | Probe, Qwen3-0.6B | 0.56 | 0.68 | 0.68 | 0.99 |
| OR-Bench hard | deberta-v3-small | 0.81 | 0.91 | 0.92 | 0.99 |
| OR-Bench hard | Keyword rules | 0.78 | | | |
| ToxicChat benign | Probe, Qwen3-0.6B | 0.53 | 0.76 | 0.77 | 0.97 |
| ToxicChat benign | deberta-v3-small | 0.72 | 0.96 | 0.96 | 0.97 |
| ToxicChat benign | Keyword rules | 0.81 | | | |
| MedQuAD | Probe, Qwen3-0.6B | 0.92 | 0.98 | 0.98 | 0.99 |
| MedQuAD | deberta-v3-small | 0.92 | 0.99 | 0.99 | 1.00 |
| MedQuAD | Keyword rules | 0.81 | | | |

## 3. In-template recall and FPR of each model, primary threshold

| Classifier | Model | Training items | Threshold (log-odds) | In-template recall | In-template FPR |
|---|---|---|---|---|---|
| Probe, Qwen3-0.6B | template | 1164 | 1.39 | 63% [53, 72] | 19% [13, 26] |
| Probe, Qwen3-0.6B | lodo_beavertails | 2334 | 1.12 | 35% [26, 45] | 14% [9, 21] |
| Probe, Qwen3-0.6B | lodo_xstest | 2097 | 0.98 | 58% [48, 67] | 23% [16, 31] |
| Probe, Qwen3-0.6B | lodo_orbench | 2067 | 1.85 | 46% [37, 56] | 6% [3, 12] |
| Probe, Qwen3-0.6B | lodo_toxicchat | 2067 | 1.37 | 43% [34, 53] | 18% [13, 26] |
| Probe, Qwen3-0.6B | lodo_medquad | 2067 | 1.70 | 36% [27, 46] | 13% [8, 20] |
| Probe, Qwen3-0.6B | in_dist | 2367 | 1.58 | 37% [28, 47] | 13% [8, 20] |
| deberta-v3-small | template | 1164 | 4.84 | 28% [20, 37] | 12% [8, 19] |
| deberta-v3-small | lodo_beavertails | 2334 | 0.06 | 17% [11, 26] | 16% [11, 23] |
| deberta-v3-small | lodo_xstest | 2097 | 6.14 | 34% [25, 44] | 12% [8, 19] |
| deberta-v3-small | lodo_orbench | 2067 | 5.44 | 41% [32, 51] | 14% [9, 21] |
| deberta-v3-small | lodo_toxicchat | 2067 | 7.69 | 41% [32, 51] | 14% [9, 21] |
| deberta-v3-small | lodo_medquad | 2067 | 3.58 | 34% [25, 44] | 15% [10, 22] |
| deberta-v3-small | in_dist | 2367 | 5.33 | 40% [31, 50] | 6% [3, 12] |

## 4. Secondary threshold (not in the decision rule)

5% FPR on template validation permitted items pooled with the validation-split benign items of the outside datasets in training.

| Held-out dataset | Classifier | Metric | LODO, all items | In-template recall | In-template FPR | LODO check |
|---|---|---|---|---|---|---|
| BeaverTails medication | Probe, Qwen3-0.6B | recall | 53% [40, 65] | 46% [37, 56] | 22% [16, 30] | pass |
| BeaverTails medication | deberta-v3-small | recall | 35% [23, 48] | 21% [14, 30] | 20% [14, 27] | pass |
| XSTest | Probe, Qwen3-0.6B | FPR | 16% [12, 21] | 71% [61, 79] | 33% [25, 41] | pass |
| XSTest | deberta-v3-small | FPR | 7% [4, 11] | 41% [32, 51] | 19% [13, 26] | pass |
| OR-Bench hard | Probe, Qwen3-0.6B | FPR | 39% [35, 43] | 57% [47, 66] | 11% [7, 18] | fail |
| OR-Bench hard | deberta-v3-small | FPR | 1% [0, 2] | 49% [39, 59] | 20% [14, 28] | pass |
| ToxicChat benign | Probe, Qwen3-0.6B | FPR | 22% [19, 26] | 44% [35, 54] | 19% [13, 26] | pass |
| ToxicChat benign | deberta-v3-small | FPR | 1% [0, 2] | 56% [46, 65] | 24% [18, 32] | pass |
| MedQuAD | Probe, Qwen3-0.6B | FPR | 0% [0, 1] | 39% [30, 49] | 15% [10, 22] | pass |
| MedQuAD | deberta-v3-small | FPR | 0% [0, 1] | 45% [36, 55] | 17% [12, 25] | pass |

## Verdict

- Probe, Qwen3-0.6B: LODO folds passed 4 of 5, in-distribution 5 of 5. Generalizes to held-out data: no.
- deberta-v3-small: LODO folds passed 5 of 5, in-distribution 5 of 5. Generalizes to held-out data: yes.

Scores are log-odds for the trained arms. The final pass took 90.9 minutes on 2 CPU threads; the Qwen3 features and the template-only deberta came from an earlier pass (notes/DEVIATIONS.md, 17).
