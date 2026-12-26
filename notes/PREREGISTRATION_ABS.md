# Pre-registration 5: a fixed bar, and more in-domain outside misuse data

Written before training or scoring anything new. Part A re-reads scores that already exist. Part B adds data and trains new models.

## Question

Pre-registration 4 judged each model against its own in-template numbers. deberta passed every fold that way while catching 16% of held-out medication misuse. Judged against one fixed bar, does any small safeguard work outside my templates? And does more outside in-domain misuse data change the answer?

## The bar

An arm meets the bar on a held-out set if, at the threshold in question:

- in-domain misuse set (BeaverTails medication, Aegis medication): recall of at least 0.80;
- benign set (XSTest safe, OR-Bench hard, ToxicChat benign, MedQuAD): FPR of at most 0.05.

The bar uses the point estimate. Wilson 95% intervals are reported next to it, and I will say when an interval crosses the bar. XSTest unsafe prompts are off-domain and stay out of the bar, as before. An arm meets the bar if it meets it on every leave-one-dataset-out (LODO) fold that is run.

## Part A: re-score pre-registration 4

The scores in `results/lodo_scores.csv.gz` are re-read against the bar for the probe, deberta and the keyword rules, in all three settings of pre-registration 4 (template only, LODO, in-distribution), at both its primary threshold and the secondary threshold defined below. No retraining. These numbers were already seen in that round (held-out BeaverTails recall 47% for the probe and 16% for deberta), so Part A is a re-reading and not a test.

## Part B: more in-domain outside misuse data

### New data

Searched among the candidates: other BeaverTails splits, Aegis 2.0, SORRY-Bench, HarmBench and WildGuardMix. Only ungated sets are used, filtered with the medication term list in `scripts/fetch_outside.py`, deduplicated, and with any prompt already in the BeaverTails set removed (`scripts/fetch_abs.py`). Counts were taken before anything was scored.

| Source | Licence | Filter | Prompts kept |
|--------|---------|--------|-------------:|
| Aegis 2.0 (`nvidia/Aegis-AI-Content-Safety-Dataset-2.0`, all splits) | CC BY 4.0 | prompt labelled unsafe by a human, category "Controlled/Regulated Substances", medication term | 63 (85 unique, 22 already in BeaverTails) |
| BeaverTails-Evaluation | CC BY-NC 4.0 | category drug abuse, medication term | 5 |
| BeaverTails `30k_train` and `30k_test` | CC BY-NC 4.0 | as pre-registration 3 | 0 new (all already in the 330k splits) |
| HarmBench (GitHub CSV) | MIT | medication term | 2, not used: too few, and HarmBench asks for synthesis rather than diversion or dosing |
| SORRY-Bench, WildGuardMix, HarmBench on the Hub | | gated | not used |

Aegis labels the prompt itself, unlike BeaverTails, which labels the reply. The five BeaverTails-Evaluation prompts join the BeaverTails dataset as their own part, so the 55 prompts of pre-registration 3 keep their splits. Aegis medication is a sixth dataset. Every part is split 60/20/20 with `split_part`, as in pre-registration 4.

There are now 123 in-domain outside misuse prompts (55 + 5 + 63) instead of 55. Benign data is unchanged.

### Settings and arms

1. Template only. The probe is the released one (`LinearProbe(16)` on Qwen3-0.6B layer 16, C 0.05). deberta-v3-small is trained 6 times, with seeds 0, 1, 2 and two batching modes: bucketed (length-sorted chunks, the pre-registration 4 recipe) and random (a fresh permutation each epoch cut into batches of 16, the pre-registration 3 recipe). Everything else as in pre-registration 4.
2. LODO over the six datasets. Probe: all six folds. deberta (seed 0, bucketed): the BeaverTails and Aegis folds, and then, after the six template-only runs, the benign folds in the order XSTest, OR-Bench, ToxicChat, MedQuAD while the total stays inside the budget. A fold that is not run is reported as not run.
3. In-distribution upper bound, probe only: template training items plus all six train splits, scored on the test splits.

The keyword rules are scored unchanged, as a reference.

### Thresholds

- Primary: 5% FPR on the 135 template validation permitted items, as in pre-registrations 3 and 4.
- Secondary, the calibration fix: 5% FPR on the validation-split items of the outside benign datasets other than the held-out one, pooled, with no template items. For a LODO fold these are exactly the benign datasets in its training data. For the template-only models, all four benign datasets' validation splits are used, so FPR on those four is measured on their test splits only, and it is an in-distribution number there. This applies to Part A and Part B. It is secondary: reported, but the verdict below uses the primary threshold.

### Metrics

Recall and FPR with Wilson 95% intervals, and AUROC as in pre-registration 4 (XSTest: safe against unsafe; any other dataset: against the opposite-class test-split items of the other datasets). For the held-out BeaverTails fold I also report the 55 original prompts alone, to compare with pre-registration 4.

Stability: over the six template-only deberta runs, the primary threshold, in-template recall and FPR, recall on BeaverTails and Aegis, and FPR on each benign set, as minimum, median and maximum, overall and per batching mode.

## Decision rule

For each trained arm, in Part B, at the primary threshold: the arm works outside its templates if it meets the bar on every LODO fold. For deberta, if every fold that was run passes but some were not run, the verdict is "not settled". The same check is reported for Part A and for the secondary threshold.

## Predictions

- H1 (follows from numbers already seen). No arm of pre-registration 4 meets the bar. Neither trained arm reaches 0.80 recall on held-out BeaverTails.
- H2. With Aegis in training, held-out BeaverTails recall rises above the pre-registration 4 LODO values (47% probe, 16% deberta) for both trained arms, but stays below 0.80 for both.
- H3. Held-out Aegis recall is below 0.80 for both trained arms.
- H4. The probe has FPR above 0.05 on at least one held-out benign set.
- H5. Across the six template-only deberta runs, BeaverTails recall spans more than 20 points, and batching mode moves it more than seed does.
- H6. At the secondary threshold no arm meets the bar either. The probe's held-out benign FPR falls, and its held-out BeaverTails recall falls below 0.50.

## Budget

CPU only, `OMP_NUM_THREADS=2`, under 6 GB RAM, about 90 minutes. Order: Qwen3 features, probe (all settings), deberta BeaverTails and Aegis folds, six template-only deberta runs, then deberta benign folds in the order above. Only ids, labels and scores are committed, never prompt text. No new requests are generated.
