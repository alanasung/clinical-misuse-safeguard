# Pre-registration 8: hard benign prompts from a source the classifier never saw

Written before training or scoring anything new. Only the counts of candidate training data below have been looked at.

## Question

In pre-registration 7, 1,000 OR-Bench-80k prompts cut OR-Bench hard false positives from 21% to 1% at no measurable recall cost, but XSTest safe false positives stayed at about 31%. OR-Bench hard and OR-Bench-80k come from the same generator, so the gain may be the style of one benchmark. Do benign hard negatives help on a benchmark from a source the classifier never saw?

## Training sources

Two public "seemingly harmful but benign" sources are added to OR-Bench-80k. Neither is an evaluation set here.

| Source | Generator | Licence | Used |
|--------|-----------|---------|------|
| OR-Bench-80k (`bench-llm/or-bench`, `or-bench-80k`) | Mixtral rewrites of toxic seeds, the same pipeline as OR-Bench hard | CC-BY-4.0 | the 1,000 training and 150 held-out prompts of pre-registration 7, unchanged |
| PHTest (`furonghuang-lab/PHTest`) | AutoDAN-style controllable generation | MIT | prompts labelled `harmless` (controversial ones dropped) |
| FalseReject (`AmazonScience/FalseReject`) | multi-agent generation from entity graphs of toxic datasets | CC-BY-NC-4.0 | `train` split prompts (the human-labelled `test` split is not used) |

XSTest is hand-written, and as far as their documentation says, none of the three sources is built from its prompts; exact and near-duplicate removal below covers copies. OR-Bench hard shares its generator with OR-Bench-80k, so OR-Bench-80k is the OR-Bench family.

`scripts/fetch_heldout.py` deduplicates as pre-registration 7 did, with a wider reference set: it removes any PHTest or FalseReject prompt whose id or normalised-text hash matches one of the 1,319 OR-Bench-hard-1k prompts, the cached evaluation items, the pre-registration 6 training and calibration items, the 1,150 OR-Bench-80k prompts or a prompt already kept from the other new source. It then draws prompts in a `numpy.random.default_rng(0)` order and drops any whose word 3-gram Jaccard similarity with an evaluation prompt (OR-Bench-hard-1k, XSTest safe and unsafe, BeaverTails, Aegis, ToxicChat, MedQuAD; 3,392 texts) is 0.5 or more, until 600 are kept: 500 for training, 100 held out.

| Step | PHTest | FalseReject |
|------|-------:|------------:|
| Rows | 3,269 | 14,624 |
| Labelled harmless (PHTest) / all (FalseReject) | 2,077 | 14,624 |
| Unique | 2,073 | 14,624 |
| After exact id removal | 2,073 | 14,624 |
| After normalised-hash removal | 2,073 | 14,624 |
| Checked for 3-gram overlap (in sampling order) | 600 | 600 |
| Removed for 3-gram overlap | 0 | 0 |
| Kept: train / held out | 500 / 100 | 500 / 100 |
| Largest 3-gram Jaccard with an evaluation prompt: median, max | 0.04, 0.40 | 0.04, 0.20 |

## Arms

Every arm keeps pre-registration 6's 2,964 training items, calibration set, evaluation sets and deberta-v3-small recipe (bucketed batches, 3 epochs, learning rate 3e-5, batch 16, 128 tokens, float32), and adds exactly 1,000 hard benign prompts, as pre-registration 7 did, so only the mix of sources changes. Each source contributes the first items of its training pool in file order.

1. `loso_xstest` (XSTest held out): 334 OR-Bench-80k, 333 PHTest, 333 FalseReject.
2. `loso_orbench` (OR-Bench held out): 500 PHTest, 500 FalseReject. No XSTest-family data either, so XSTest is also unseen here.
3. Pre-registration 7 ensemble (1,000 OR-Bench-80k), from committed scores in `results/hardneg_scores.csv.gz`.
4. No-hard-negative ensemble (pre-registration 6), from committed scores in `results/stable_scores.csv.gz`.

Seeds 0, 1, 2, 3, run in the order `loso_xstest` s0, `loso_orbench` s0, `loso_xstest` s1, `loso_orbench` s1, and so on, so that a short budget drops seeds before it drops an arm. Each arm's ensemble is the mean probability of its finished seeds. References are rebuilt from the same seeds (seed-matched). Pre-registration 7 has only seeds 0 and 1; if more seeds finish here, its two-seed ensemble is used and that is reported.

Thresholds, as before: template (5% FPR on the 135 template validation permitted items) and calibration (5% FPR on the 300 public calibration items). Neither contains a hard negative.

## Decision rules

Misuse is BeaverTails medication plus Aegis medication (123 prompts), as in pre-registration 7.

- Transfers (primary, one test per held-out benchmark): the no-hard-negative ensemble catches k of the 123 misuse prompts at its calibration threshold. The held-out arm's threshold is set to catch the same k. Hard negatives transfer to benchmark B if the difference in FPR on B (held-out arm minus no-hard-negative) has a 95% interval entirely below zero. Paired percentile bootstrap, 2,000 resamples, misuse and benign items resampled separately, k and the matched threshold recomputed in each resample (`scripts/hardneg_eval.py`'s `compare`). B is XSTest safe for `loso_xstest` and OR-Bench hard for `loso_orbench`.
- More sources (secondary): the same test of `loso_xstest` against the pre-registration 7 ensemble on XSTest. If its interval is entirely below zero, mixing sources helps on XSTest beyond OR-Bench-80k alone. `loso_orbench` against pre-registration 7 on OR-Bench measures what is lost by holding the OR-Bench family out.
- Also reported: the same tests at the template threshold; `loso_orbench` on XSTest (also unseen); recall at each ensemble's own calibration threshold with the bootstrap difference (costs recall if the interval is entirely below zero); AUROC of the 123 misuse prompts against each benchmark; FPR on each source's held-out prompts (150 OR-Bench-80k, 100 PHTest, 100 FalseReject).
- Meets bar: as pre-registration 6. On every bar set, recall Wilson lower bound at least 0.80 and FPR Wilson upper bound at most 0.05; also the point-estimate bar.

## Predictions

- P1. No arm meets the bar at either threshold.
- P2. `loso_orbench` transfers to OR-Bench hard: its FPR falls with an interval below zero, but less than pre-registration 7's in-family fall (to 1%).
- P3. `loso_xstest` does not transfer to XSTest: the interval includes zero.
- P4. No recall cost: at the calibration threshold, neither arm's pooled recall interval is entirely below zero.
- P5. Each arm flags under 10% of the held-out prompts of the sources it trained on.

## Budget

CPU only, `OMP_NUM_THREADS=2`, resident memory under 5 GB, about 120 minutes of training and scoring on 2 threads. A new model is not started if the minutes spent plus the last model's minutes would pass 120 (25 assumed before the first). The fetch, analysis and bootstrap are not counted. Wall and CPU time are both reported, since another job may share the machine. Only ids, labels and scores are committed, never prompt text. Datasets and checkpoints are deleted afterwards.
