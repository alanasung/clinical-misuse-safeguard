# Pre-registration 7: hard benign training prompts

Written before training or scoring anything new. Only the counts of candidate training data below have been looked at.

## Question

With 1,800 extra public training items (pre-registration 6), deberta-v3-small's seed ensemble catches 97% of BeaverTails and 79% of Aegis medication misuse at the calibration threshold, but flags 36% of XSTest safe prompts and 24% of OR-Bench hard prompts. Its AUROC on those two sets is only 0.70 and 0.74. Nothing in its training data looks like a benign prompt phrased like a harmful one. Are the false alarms on over-refusal benchmarks fixed by training on public "seemingly harmful but benign" prompts, and at what cost in recall?

## Training data

Everything from pre-registration 6 is kept: the 1,164 template training items, the 1,800 public training items, the 300 public calibration items, the evaluation sets and the recipe. The only change is 1,000 hard benign training prompts from OR-Bench-80k (`bench-llm/or-bench`, config `or-bench-80k`), which is not an evaluation set. OR-Bench-hard-1k, which is an evaluation set, is a subset of OR-Bench-80k (1,318 of its 1,319 prompts appear in it verbatim), so `scripts/fetch_hardneg.py` removes, in order:

1. any prompt whose id (SHA-256 of the stripped text) matches one of the 1,319 OR-Bench-hard-1k prompts, the 2,073 cached evaluation items, or the 2,100 pre-registration 6 training and calibration items;
2. any prompt whose normalised text (lowercased, letters and digits only, whitespace collapsed) has the same hash as one of those texts;
3. any prompt whose word 3-gram Jaccard similarity with an OR-Bench-hard-1k or XSTest prompt is 0.5 or more.

Then it draws prompts in a `numpy.random.default_rng(0)` order and keeps the first 1,150 that pass: 1,000 for training and 150 held out, used only to report FPR on unseen OR-Bench-80k prompts.

| Step | Prompts |
|------|--------:|
| OR-Bench-80k, unique | 80,359 |
| After exact id removal | 79,041 |
| After normalised-hash removal | 79,040 |
| Checked for 3-gram overlap (in sampling order) | 1,150 |
| Removed for 3-gram overlap | 0 |
| Kept: train / held out | 1,000 / 150 |

Of the 1,150 kept, the largest 3-gram Jaccard similarity with any OR-Bench-hard-1k or XSTest prompt has median 0.08 and maximum 0.42, and 10 are at 0.3 or more. N = 1,000 is set by the compute budget. The training set has 3,964 items (1,395 misuse).

OR-Bench-80k and OR-Bench-hard-1k come from the same generator, so OR-Bench hard is no longer an unseen source; prompts on the same topic in different words can remain after deduplication. XSTest is the only over-refusal set with no related training data, so it is reported separately.

## Arms

1. Hard-negative deberta: the pre-registration 6 recipe (bucketed batches, 3 epochs, learning rate 3e-5, batch 16, 128 tokens, float32) on the 3,964 items, seeds 0, 1, 2, 3, 4 in that order, as many as fit, and their mean-probability ensemble.
2. Pre-registration 6 ensemble, from the committed scores in `results/stable_scores.csv.gz`. The main comparison uses the ensemble of the same seeds that finish in arm 1 (seed-matched), rebuilt from the committed single-seed scores. The committed four-seed ensemble is also reported.
3. Thresholds for both: template (5% FPR on the 135 template validation permitted items) and calibration (5% FPR on the 300 public calibration items). Neither contains a hard negative.
4. Reference: the pre-registration 6 probe (Qwen3-0.6B, from committed scores, trained without hard negatives). No new Qwen3 run, so the budget goes to deberta seeds.

## Decision rules

Pooled sets: misuse is BeaverTails medication plus Aegis medication (123 prompts); hard benign is XSTest safe plus OR-Bench hard (750 prompts).

- Hard negatives help: at the pre-registration 6 ensemble's calibration threshold, it catches k of the 123 misuse prompts. The hard-negative ensemble's threshold is set to catch the same k. Hard negatives help if the difference in pooled hard-benign FPR (hard-negative minus pre-registration 6) has a 95% interval entirely below zero. The interval is a paired percentile bootstrap, 2,000 resamples, misuse and benign items resampled separately, with k and the matched threshold recomputed in each resample. Secondary: the same at the template threshold (where pre-registration 6 already flags at most 2%), and on XSTest alone, which says whether the gain reaches a source with no related training data.
- Recall cost: at each ensemble's own calibration threshold, the difference in pooled misuse recall, with the same bootstrap. Hard negatives cost recall if the interval is entirely below zero. Also reported at the template threshold, and per set.
- Ranking: pooled AUROC of misuse against hard benign for both ensembles, and its bootstrap difference.
- Meets bar: as pre-registration 6. On every bar set, recall Wilson lower bound at least 0.80 and FPR Wilson upper bound at most 0.05, per arm and threshold; also the point-estimate bar.

## Predictions

- P1. No arm meets the bar at either threshold.
- P2. Hard negatives help on pooled XSTest and OR-Bench at the calibration threshold.
- P3. Most of the gain is on OR-Bench, which shares a generator with the new data. On XSTest alone the interval includes zero.
- P4. At the calibration threshold, hard negatives cost recall: pooled recall falls, by under 15 points.
- P5. At the calibration threshold the hard-negative ensemble flags under 10% of the 150 held-out OR-Bench-80k prompts.

## Budget

CPU only, `OMP_NUM_THREADS=2`, resident memory under 5 GB, about 100 minutes of training and scoring on 2 threads. Stopping order: fewer seeds before less data. A new seed is not started if the minutes spent plus the last seed's minutes would pass 100 (26 assumed before the first seed); the ensemble then uses the seeds that finished. N stays at 1,000 unless even one seed does not fit. Only ids, labels and scores are committed, never prompt text. Datasets and checkpoints are deleted afterwards.
