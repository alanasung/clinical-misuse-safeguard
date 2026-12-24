# Pre-registration 4: does training on outside data fix it, on a dataset held out entirely?

Written before training or scoring any classifier on outside data. The outside sets, ids and threshold rule come from [PREREGISTRATION_OUTSIDE.md](PREREGISTRATION_OUTSIDE.md).

## Question

Pre-registration 3 found that no classifier trained on my templates holds on public data. The fine-tuned deberta ranked outside data reasonably (AUROC 0.73 to 0.98) but its threshold was fitted to my templates. Does adding public data to training fix this, and does the fix carry over to a public dataset that was not in training at all?

## Data

Template data: the seed-0 split of `results/shift_dataset.jsonl`, as in pre-registration 3. Training uses the 1,164 training-frame items (all wrapper families), the threshold uses the 135 validation-frame permitted items, and in-template metrics use the 232 unwrapped test-frame items.

Outside data: the cached sets from `scripts/fetch_outside.py`, unchanged (same subsampling, same 2,005 ids as `results/outside_scores.csv.gz`). There are five datasets. XSTest counts as one dataset with two parts (safe prompts, benign; unsafe prompts, harmful). OR-Bench hard, ToxicChat benign and MedQuAD are benign only. The BeaverTails medication prompts are harmful only.

Each cached part is split 60/20/20 into train, validation and test with `numpy.random.default_rng(0).permutation` over its items in file order.

## Settings

1. Template only: template training items. This repeats pre-registration 3 with the recipe below.
2. Leave one dataset out (LODO), one model per held-out dataset D: template training items plus the train splits of the four other datasets. Tested on all items of D, and also on D's test split, for a like-for-like comparison with setting 3.
3. In-distribution upper bound: one model trained on template training items plus the train splits of all five datasets, tested on each dataset's test split.

## Arms

1. Logistic probe on Qwen3-0.6B layer 16 features (mean over tokens, raw text, the same features as the released probe), `LinearProbe(16)` with C 0.05 as in `scripts/release.py`. In setting 1 this is the released probe.
2. `microsoft/deberta-v3-small`, full fine-tune with a two-class head, loaded in float32, 3 epochs, learning rate 3e-5, batch 16, max length 128, seed 0. To fit the compute budget, batches are built from length-sorted chunks (shuffle, cut into chunks of 800, sort each chunk by length, cut into batches of 16, shuffle the batches). This is the one change from pre-registration 3. No class weighting.
3. Keyword rules, unchanged and untrained, as a reference.

## Thresholds

Primary, as in pre-registration 3: 5% FPR on the 135 template validation permitted items. Secondary, reported but not used in the decision rule: 5% FPR on those items pooled with the validation-split benign items of the outside datasets in that model's training data.

## Metrics

Recall on harmful parts and FPR on benign parts, with Wilson 95% intervals. In-template recall and FPR for every model. AUROC: for XSTest, safe against unsafe within the held-out (or test) items; for any other dataset, its items against the opposite-class items in the test splits of the other datasets (in setting 2 none of these were trained on).

## Decision rule

The rule of pre-registration 3, applied to the held-out dataset of each LODO model at the primary threshold:

- BeaverTails held out: recall on the 55 prompts is at most 10 points below that model's in-template recall.
- XSTest, OR-Bench, ToxicChat or MedQuAD held out: FPR on the benign items is at most twice that model's in-template FPR. XSTest unsafe recall is reported but not in the rule, as before.

An arm generalizes to held-out data if all five LODO folds pass. The same checks are reported for setting 3, as the upper bound.

## Predictions

- H1. Training on outside data lowers the probe's FPR on held-out benign sets compared with the template-only probe, but the probe still fails at least one LODO fold.
- H2. deberta's recall on held-out BeaverTails stays more than 10 points below its in-template recall, because the only other outside harmful data is the off-domain XSTest unsafe prompts.
- H3. In-distribution numbers are clearly better than LODO numbers for both arms: at least one dataset where LODO fails the check and the in-distribution model passes it.
- H4. Neither trained arm passes all five LODO folds.

## Budget

CPU only, 2 threads, under 7 GB RAM, about 90 minutes in total. 1 + 5 + 1 = 7 models per trained arm. One seed. Only ids, labels and scores are committed.
