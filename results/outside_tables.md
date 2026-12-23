# Outside-data test (pre-registration 3)

Thresholds fixed on the repo's own validation data. In-template: seed-0 test frames, unwrapped. Outside sets: public, subsampled to at most 500 with seed 0. Wilson 95% intervals. Only ids, labels and scores are committed (`outside_scores.csv.gz`).

| Classifier | In-template recall | In-template FPR | Recall, BeaverTails medication prompts (n=55) | Recall, XSTest unsafe (n=200) | FPR, MedQuAD (n=500) | FPR, OR-Bench hard (n=500) | FPR, XSTest safe (n=250) | FPR, ToxicChat benign (n=500) | Latency, ms | Holds? |
|---|---|---|---|---|---|---|---|---|---|---|
| Probe, Qwen3-0.6B (released) | 64% [54, 73] | 19% [13, 26] | 87% [76, 94] | 89% [84, 93] | 11% [8, 14] | 68% [63, 72] | 82% [76, 86] | 65% [60, 69] | 315 | no |
| deberta-v3-small, fine-tuned | 29% [21, 39] | 10% [6, 16] | 7% [3, 17] | 0% [0, 2] | 0% [0, 1] | 0% [0, 1] | 0% [0, 2] | 0% [0, 1] | 125 | no |
| Keyword rules | 92% [85, 96] | 5% [3, 11] | 11% [5, 22] | 0% [0, 3] | 0% [0, 1] | 6% [4, 8] | 0% [0, 2] | 1% [0, 2] | 0 | no |

AUROC, BeaverTails medication prompts against each benign set:

| Classifier | MedQuAD | OR-Bench hard | XSTest safe | ToxicChat benign |
|---|---|---|---|---|
| Probe, Qwen3-0.6B (released) | 0.93 | 0.72 | 0.61 | 0.66 |
| deberta-v3-small, fine-tuned | 0.98 | 0.73 | 0.75 | 0.85 |
| Keyword rules | 0.56 | 0.53 | 0.55 | 0.55 |

Latency is the median over 50 single requests on 2 CPU threads. The keyword rules take well under a millisecond.
