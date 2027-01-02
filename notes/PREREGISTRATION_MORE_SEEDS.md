# Pre-registration 9: more seeds, and intervals that include seed variance

Written before training or scoring anything new. No new data has been fetched or looked at.

## Question

Pre-registrations 7 and 8 stopped at two deberta seeds per arm, and single seeds differ by 9 to 13 points on XSTest. Their bootstrap intervals resample items with the trained models held fixed, so they leave out seed variance. With more seeds, and with seeds resampled inside the bootstrap, which of their verdicts keep their reading?

## Data, splits, thresholds and recipe

Exactly as committed. The same fetch scripts, the same 2,964 base training items, the same 1,000 hard benign prompts per arm (`results/heldout.json`'s `train_hardneg_ids` for the two held-out-source arms, the 1,000 OR-Bench-80k training prompts for pre-registration 7's arm), the same calibration and evaluation sets, the same deberta-v3-small recipe (bucketed batches, 3 epochs, learning rate 3e-5, batch 16, 128 tokens, float32) and the same two thresholds (template: 5% FPR on the 135 template validation permitted items; calibration: 5% FPR on the 300 public calibration items). Before training, the ids of the re-fetched training, calibration and evaluation items are checked against the committed score files; any mismatch stops the run.

## Arms and seeds

| Arm | Committed seeds | New seeds |
|-----|-----------------|-----------|
| No hard negatives (pre-registration 6) | 0, 1, 2, 3 in `results/stable_scores.csv.gz` | none needed: seeds 2 and 3 were trained with this recipe and data in pre-registration 6 |
| OR-Bench-80k (pre-registration 7) | 0, 1 | 2, 3 |
| XSTest held out (`loso_xstest`, pre-registration 8) | 0, 1 | 2, 3 |
| OR-Bench held out (`loso_orbench`, pre-registration 8) | 0, 1 | 2, 3 |

Run order: `loso_orbench` s2, `loso_orbench` s3, `loso_xstest` s2, `loso_xstest` s3, OR-Bench-80k s2, OR-Bench-80k s3. This drops whole arms before it leaves an arm with a third seed but not a fourth. `loso_orbench` goes first because its OR-Bench transfer is the only pre-registration 8 primary verdict that says an effect is real, so it is the one more seeds could overturn. Pre-registration 7's primary contrast is kept in every case, at two seeds, by the two-level bootstrap below.

## Two-level bootstrap

For each contrast of a new arm N against a reference R, the point estimate uses the seed-matched ensembles, as before: both arms' mean-probability ensembles over the seeds N has finished (R has them all). Each of 2,000 resamples:

1. draws |seeds| seeds with replacement for N and, independently, for R (the arms are trained on different data, so a seed is not a pairing);
2. builds each arm's ensemble from its drawn seeds and recomputes both of its thresholds on the fixed validation and calibration items;
3. resamples the 123 misuse prompts and the benign prompts of the benchmark separately, with the same indices for both arms, and computes the statistic exactly as `scripts/hardneg_eval.py`'s `compare` does: the FPR difference at matched recall (k from R's threshold, N's threshold set to catch the same k), the recall difference at each arm's own threshold, and the AUROC difference.

The 95% interval is the 2.5th and 97.5th percentiles. An item-only interval for the same members (pre-registrations 7 and 8's method) is reported beside it. With two or four seeds the seed level is coarse (three or 35 distinct multisets), and the percentile bootstrap understates variance with few units; this is reported, not corrected.

## Contrasts re-evaluated

Pre-registration 7 (OR-Bench-80k against no hard negatives):

- H7-primary: matched-recall FPR difference on pooled XSTest and OR-Bench at the calibration threshold. Verdict was "helps" (interval below zero).
- H7-xstest: the same on XSTest alone. Verdict was "no effect shown" (interval includes zero).
- H7-recall: pooled recall difference at each arm's calibration threshold. Verdict was "no recall cost shown".

Pre-registration 8:

- H8-transfer-orbench (primary): `loso_orbench` against no hard negatives, OR-Bench, calibration threshold. Verdict was "transfers".
- H8-transfer-xstest (primary): `loso_xstest` against no hard negatives, XSTest, calibration threshold. Verdict was "does not transfer".
- H8-more-sources: `loso_xstest` against OR-Bench-80k, XSTest. Verdict was "no help shown".
- H8-recall: each arm's recall difference against no hard negatives at the calibration threshold. Verdicts were "costs recall" for `loso_xstest` and "no cost shown" for `loso_orbench`.
- Bar verdicts: every arm's ensemble against the fixed bar, at both thresholds, with its finished seeds. All were "fails bar".

The template-threshold versions are also reported, as secondary.

## Decision rule

A verdict keeps its reading if the two-level interval, on all finished seeds, gives the same yes or no as the committed verdict by the committed rule (interval entirely below zero). A verdict that said "yes" and whose two-level interval now includes zero is reported as "no longer shown". A verdict that said "no" and whose interval now lies below zero is reported as reversed. The same readings on the committed two seeds alone are also reported, to separate the effect of the new seeds from the effect of the wider interval.

## Predictions

- P1. No arm meets the bar at either threshold with more seeds.
- P2. H7-primary and H8-transfer-orbench keep their reading: both were large (-14.4 and -12.8 points) against single-seed differences on OR-Bench that were a few points.
- P3. H8-recall for `loso_xstest` (-3.2 points, interval -6.5 to -0.8) does not keep its reading: its interval was close to zero and seed variance moves recall by many points.
- P4. The "no effect shown" verdicts on XSTest keep their reading.

## Budget

CPU only, `OMP_NUM_THREADS=2`, `MALLOC_ARENA_MAX=2`, resident memory under 5 GB, about 120 minutes of process CPU time for training and scoring (wall time is also reported). A new model is not started if the CPU minutes spent plus the last model's CPU minutes would pass 120 (52 assumed before the first, pre-registration 8's mean). The fetch, the id check and the bootstrap are not counted. Only ids, labels and scores are committed, never prompt text. Datasets and checkpoints are deleted afterwards.
