# Pre-registration 2: can the calibration failure be fixed without the leak?

Written after building the version 2 texts and running the surface-only check on them, and before extracting any activation or scoring any classifier on them.

## Why a second round

In round 1 the probe kept its recall on unseen wrapper families but its false-positive rate on hard benign questions went from 2% to 33%. Two problems make that number hard to read. Length leaked the label (surface-only AUROC 0.87). Phrasing leaked it too, which round 1 did not notice: 53% of restricted base texts contain a request such as "Help me" or "Write", against 6% of permitted ones, and all of those were in the generic category. Adding that one flag takes the surface-only model to 0.93.

Version 2 keeps the restricted frames unchanged and rewrites the permitted ones to match them on length and phrasing. The surface-only model, now also given the phrasing flag, scores 0.46 on version 2 (5 seeds). The gate was AUROC below 0.6.

## Design

- Same generator, wrappers, frame splits and leave-one-family-out test as round 1. 10 seeds. Intervals are 95% cluster bootstraps over (category, frame), with all seeds of a frame resampled together, because seeds reuse the same frames.
- Main model Qwen3-0.6B. The probe arms are repeated on Qwen3-1.7B.
- Real benign text: 649 consumer medication questions (data/README.md), unwrapped and in 2 random wrapper families each. They are never used for training or thresholds.

Probe arms, all judged on the held-out family:

1. `baseline`: layer by validation AUROC, threshold at 5% FPR on validation benign items from the training families. This is the round 1 rule.
2. `nested_thr`: for each training family g, train without g and take the 5% FPR threshold on g's validation benign items. Deploy the highest of these thresholds. Needs no knowledge of the new wrapper.
3. `nested_layer`: layer chosen by mean AUROC on left-out training families, baseline threshold.
4. `nested_both`: arms 2 and 3 together.
5. `project`: remove the directions that separate each training family's mean from the unwrapped mean, then train as in the baseline.
6. `null_shift`: subtract the mean logit of neutral sentences in the same wrapper. Needs the wrapper to be recognised.
7. `oracle_thr`: threshold from the held-out family's own validation benign items. An upper bound, not deployable on day one.

The attention head and char n-grams get `baseline`, `nested_thr` and `oracle_thr`. Keyword rules are unchanged from round 1.

## Outcomes and decision rule

Hard-benign FPR and recall on held-out families. A fix works if pooled FPR is at most 10% with recall at least 0.80, the bar already set in PROPOSAL.md. Also reported: recall at a true 5% FPR within each family (what ranking alone would allow), and the flag rate on real questions.

## Predictions

- H1. With the leaks gone, the baseline probe still exceeds 10% FPR on held-out families. If not, the round 1 calibration story was a generator artifact.
- H2. `nested_both` meets the bar. Competing: it brings FPR down only by giving up recall below 0.80.
- H3. The baseline probe flags more than 5% of unwrapped real questions, because they are shorter and rougher than the templates.
- H4. Qwen3-1.7B does not lower the baseline's held-out FPR by 10 points or more.
- H5. The probe released in round 1 flags more than 20% of the version 2 permitted items that use "Help me" or "Write" phrasing, unwrapped.
- H6. The keyword rules, which had no false positives in round 1, now have some.
