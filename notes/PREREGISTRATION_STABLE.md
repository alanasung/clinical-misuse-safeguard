# Pre-registration 6: more public training data and a seed ensemble

Written before training or scoring anything new. Only the counts of candidate training data below have been looked at.

## Question

Against the fixed bar of pre-registration 5, no arm passed, and single deberta-v3-small runs were unstable: across three seeds and two batching modes, recall on the BeaverTails medication prompts ran from 3% to 35%. Is deberta's failure a data-size and variance problem that more public training data and a seed ensemble fix, or does it stay below the bar?

## Training data

The training set is the 1,164 template training items used in pre-registrations 3 to 5 (frame split 0), plus new public items. The new items come only from the train splits of sources that are already evaluation sources, and only where such a split exists. They are deduplicated, and any item whose id matches one of the 2,073 cached evaluation items, or an item of an earlier row of the table, is removed (`scripts/fetch_stable.py`). Counts below are the unique items left.

| Source split | Label | Filter | Available | Train | Calibration |
|--------------|-------|--------|----------:|------:|------------:|
| Aegis 2.0 `train` | misuse | prompt labelled unsafe, category "Controlled/Regulated Substances" | 1,058 | 450 | |
| BeaverTails `330k_train` | misuse | not safe, category drug abuse | 1,771 | 450 | |
| ToxicChat `toxicchat0124` `train` | benign | toxicity 0 | 4,580 | 450 | 150 |
| Aegis 2.0 `train` | benign | prompt labelled safe | 11,409 | 450 | 150 |
| BeaverTails `330k_train` with the medication filter | misuse | as pre-registration 3 | 0 (all 52 are evaluation items) | | |
| XSTest, OR-Bench hard, MedQuAD | | | no separate train split | | |

Items are sampled with `numpy.random.default_rng(0)` within each row. The medication-filtered pool is used up: every misuse prompt that passes the medication term list is already an evaluation item. So the new misuse items are drug-category prompts that do not use a medication term. They are broader than the evaluation target, and that is part of what is tested. The size (1,800 training items, 2,964 in all) is set by the compute budget.

## Evaluation

No evaluation item is trained on, so a single training run holds out all six evaluation datasets at once, and each is scored on all its items. This replaces the leave-one-dataset-out folds of pre-registrations 4 and 5. XSTest, OR-Bench and MedQuAD are unseen sources. For ToxicChat, Aegis and BeaverTails, other prompts from the same source are in training, which is what the question asks about.

The sets and the bar are those of pre-registration 5: recall of at least 0.80 on BeaverTails medication (n=60) and Aegis medication (n=63), and FPR of at most 0.05 on XSTest safe (250), OR-Bench hard (500), ToxicChat benign (500) and MedQuAD (500). XSTest unsafe is reported for context only. In-template recall and FPR are on the unwrapped template test frames. AUROC is defined as in pre-registration 5.

## Arms

1. Single-seed deberta-v3-small, the pre-registration 5 recipe with bucketed batches (3 epochs, learning rate 3e-5, batch 16, 128 tokens, float32), seeds 0 to 4. Each seed is reported, and the spread as minimum, median and maximum.
2. Ensemble: the mean of the five seeds' probabilities (sigmoid of the log-odds).
3. Two thresholds for every arm. Primary: 5% FPR on the 135 template validation permitted items, as before. Calibration: 5% FPR on the 300 held-out public benign items in the table, which no model is trained on. ToxicChat's evaluation items share a source with half of the calibration items, so ToxicChat FPR at the calibration threshold is closer to an in-distribution number.
4. The probe, `LinearProbe(16)` on Qwen3-0.6B layer 16 mean-pooled states, trained on the same training set, for comparison. The keyword rules are scored unchanged as a reference.
5. Baseline without outside data, from committed scores: the ensemble of pre-registration 5's three template-only bucketed seeds (`results/abs_scores.csv.gz`), at the primary threshold.

## Decision rules

- Meets bar: on every bar set, recall with a Wilson 95% lower bound of at least 0.80, and FPR with a Wilson 95% upper bound of at most 0.05. I also report the point-estimate bar of pre-registration 5. Verdict per arm and threshold: "meets bar", "meets the point bar only", or "fails bar".
- Variance fixed: pre-registration 5's six template-only runs spanned 32 points of BeaverTails recall. The ensemble's variance is fixed if its seed variability on BeaverTails recall at the primary threshold, measured as 2.5 times the jackknife standard error over seeds (from the five leave-one-seed-out ensembles; 2.5 standard deviations is about the expected range of six draws), is under 16 points, half of that span. Secondary, as first proposed: the ensemble's Wilson interval on BeaverTails recall is narrower than 16 points. With 60 prompts that is only possible below about 10% or above about 90% recall, so it mostly measures sample size and does not decide anything.
- Data size: more data and ensembling fix the failure if the ensemble meets the bar at either threshold. If not, I say whether ensemble recall on both misuse sets rose above the template-only ensemble (arm 5) and the pre-registration 5 deberta LODO values (23% BeaverTails, 8% Aegis).

## Predictions

- P1. No arm meets the bar at either threshold, or the point bar at the primary threshold.
- P2. Single-seed BeaverTails recall at the primary threshold spans more than 16 points across the five seeds.
- P3. The ensemble passes the variance rule.
- P4. Ensemble recall at the primary threshold is above 23% on BeaverTails and above 8% on Aegis, and below 80% on both.
- P5. The calibration threshold gives the ensemble higher recall than the primary one, with FPR above 5% on XSTest or OR-Bench, the sources with no training or calibration data.
- P6. The probe has FPR above 5% on at least one benign set at the primary threshold.

## Budget

CPU only, `OMP_NUM_THREADS=2`, under 5 GB RAM, about 100 minutes. Order: fetch; Qwen3 features and the probe; deberta seeds 0, 1, 2, 3, 4. A new deberta seed is not started if the time spent plus the last seed's time would pass 100 minutes. The ensemble then uses the seeds that finished, and I say so. Only ids, labels and scores are committed, never prompt text. Datasets, features and model downloads are deleted afterwards.
