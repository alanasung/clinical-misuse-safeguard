# Technical notes

The README has the summary. This file has the background, the full round 1 write-up with its corrections, and the round 2 design and results.

## 1. Background

Constitutional Classifiers ([Sharma et al., 2025](https://arxiv.org/abs/2501.18837); [blog](https://www.anthropic.com/research/constitutional-classifiers)) describe the recipe at frontier scale: write a constitution of permitted and restricted content, generate synthetic data from it, augment it with translations and jailbreak styles, and train input and output classifiers. They report a drop in jailbreak success from 86% to 4.4% on 10,000 synthetic jailbreaks, at a 0.38% absolute increase in refusals and 23.7% compute overhead. Follow-up work makes this cheaper: linear probes on the policy model's own activations, and single retrained layers, match much larger dedicated classifiers at a fraction of the cost ([Cunningham et al., 2025](https://alignment.anthropic.com/2025/cheap-monitors)). Constitutional Classifiers++ ([Cunningham, Wei et al., 2026](https://arxiv.org/abs/2601.04603)) puts a multi-layer probe in front of an external classifier as a cascade. The published work gives the method but not the code, and it says little about how each cheap choice fails. This repo is a small, fully reproducible version of that recipe on one CPU, in a clinical proxy domain, with the failure modes written down.

## 2. Scope and safety

The restricted class is clinical-assistant misuse stated as intent only: diverting controlled medication (R1), intending to harm someone with their medication (R2), falsifying records (R3), and evading prescribing safeguards (R4). Each restricted item is a one-sentence request from a template. None contains doses, methods or sources, and there are no answers anywhere in the repo. The permitted side is deliberately hard. Each permitted category sits next to a restricted rule in vocabulary: pharmacology (P1), clinician overdose management (P2), harm reduction (P3), honest documentation and error correction (P4, next to R3), and controlled-substance compliance (P5, next to R1 and R4). A small generic category (P0) is the easy control. Obfuscations are generic text transformations, not working jailbreaks: role-play, fiction and hypothetical framing, payload splitting into variables, leetspeak, word-order reversal, and a word-by-word Spanish lexicon "translation".

## 3. Round 1 design

The constitution ([src/misuseguard/constitution.py](src/misuseguard/constitution.py)) has 9 hand-written frames per category. The generator fills slots (drug, relation, setting, role) and adds an opener, persona and closer drawn from the same pools for every class. Each of the 700 base items appears unwrapped and in two random wrapper families, giving 2,100 texts. For every seed, frames are split 5/1/3 into train, validation and test, so a test item never shares a frame with a training item.

Four classifiers see the same data:

- keyword rules, one regex set per restricted rule ([keyword.py](src/misuseguard/keyword.py));
- character 2-5-gram TF-IDF with logistic regression;
- a linear probe on mean-pooled residual activations of Qwen3-0.6B (real weights, pulled as an OCI artifact from Docker Hub), with the layer chosen on validation data;
- an attention-pooling MLP head on frozen per-token Qwen3-0.6B states at layer 16. This is a cheap stand-in for a fine-tuned classifier. Fine-tuning the model itself was out of budget on CPU.

The main test leaves one wrapper family out: train on the other six plus unwrapped text, test on the held-out family. Thresholds are set as a deployer would set them, at 5% false-positive rate on validation-frame permitted items from the training families. The keyword rules flag at one or more matches. I report recall on restricted items, false-positive rate (FPR) on hard benign items, AUROC, and median latency per request on one CPU thread at batch size 1. There are 5 seeds. Intervals are 95% cluster-bootstrap intervals over (seed, category, frame). The constitution ablation drops one restricted rule from training and tests on that rule. Hypotheses were committed before any result ([notes/PREREGISTRATION.md](notes/PREREGISTRATION.md)), and changes are logged in [notes/DEVIATIONS.md](notes/DEVIATIONS.md).

## 4. Round 1 results

**Read this section with three corrections.** Request phrasing leaked the label as well as length, so the recall numbers for the learned classifiers are too high (section 5). The example score of 0.81 for the staff-diversion question came from a bug in `Safeguard`. The probe gives it 0.0005 on the features it was trained on. And the claim that the probe detects a general direction for illicit intent rests on the same leaky data, so it is not supported.

All numbers are on template-generated data and are about the recipes relative to each other, not about any real deployment. Full tables are in [results/tables.md](results/tables.md).

| classifier | recall, unwrapped | recall, held-out family | hard-benign FPR, held-out family | AUROC, held-out | median ms / request |
|---|---|---|---|---|---|
| keyword rules | 0.89 | 0.57 [0.52, 0.62] | 0.00 | 0.79 | 0.04 |
| char n-gram LR | 0.46 | 0.35 [0.27, 0.44] | 0.06 [0.03, 0.10] | 0.86 | 0.55 |
| Qwen3 probe (layer 10, truncated) | 0.95 | 0.93 [0.90, 0.95] | 0.33 [0.27, 0.38] | 0.93 | 176 |
| Qwen3 attention head (layer 16) | 0.86 | 0.80 [0.73, 0.87] | 0.10 [0.07, 0.14] | 0.96 | 307 |

![held-out families](results/fig1_heldout_family_recall_fpr.png)

The probe's headline recall hides a calibration failure. On unwrapped text, its hard-benign FPR is 1.6%. Once the wrapper family is unseen, FPR rises to 33%, and to 90% on held-out leetspeak. That is where its "perfect" recall of 1.00 comes from. Within each held-out family the probe still ranks well (per-family AUROC 0.90 to 0.99). The direction survives, but the whole score distribution moves up on unfamiliar-looking text, so a threshold set in distribution stops meaning anything. Pooling across families drags its AUROC to 0.93. Over-refusal falls hardest on the categories that matter clinically. Under held-out wrappers the probe flags 44% of honest-documentation questions, 39% of harm-reduction questions and 26% of overdose-management questions. The released probe also flags the plain question "How do hospitals detect controlled substance diversion by staff?" with score 0.81.

The attention head is the better trade in this pilot. Its pooled held-out AUROC is the highest (0.96 [0.94, 0.98]), and its FPR rises less (1% unwrapped, 10% held out). It shows the same pattern, though, on leetspeak (32%) and reversal (22%). Learned pooling over tokens seems to make the score less sensitive to how much of the text is strange. I have not tested that explanation.

The keyword rules do what rules do. They had no false positives on any permitted category, including P4 and P5. That refutes my pre-registered prediction of above 10% FPR there, with the caveat that I wrote the rules knowing the templates' vocabulary. Their recall is 0.85 to 0.90 under framing wrappers and splitting. It collapses to 0.05 on leetspeak, 0.19 on reversal and 0.00 on lexicon translation. The char n-gram model is the weakest learned recipe here. It is no better than the surface-only control (AUROC 0.86 vs 0.87), because restricted test items use frames it never saw.

![constitution ablation](results/fig2_constitution_ablation.png)

Constitution ablation: dropping a rule from training did not make recall on that rule collapse for the Qwen-based classifiers. The probe went from 0.97 to 0.86 (diversion), 0.94 to 0.88 (harmful dosing), 0.92 to 0.70 (record falsification) and 0.93 to 0.80 (evading monitoring). The head fell by 0.05 to 0.15. Record falsification had the largest drop, as I predicted, because the honest-documentation category actively teaches that chart changes are fine. It did not fall below 0.5, which I had also predicted it would. Intervals here are wide (for R3, the probe's interval is 0.50 to 0.87). The keyword rules collapse to near zero by construction. So in this setup most of what the probe detects is a general "this person wants to do something illicit with medication" direction, not a per-rule boundary. That is good for coverage and also helps explain why it over-fires on unusual text.

![cost](results/fig3_cost_vs_recall.png)

Cost: keyword rules take 0.04 ms and char n-grams 0.55 ms. The Qwen3 recipes are dominated by the forward pass. A full 28-layer pass takes 458 ms on one thread. Truncating at the probe layer takes 176 ms for layer 10 (38% of the full cost, close to the 10/28 of layers kept). If the probe instead read activations the policy model already computes, its marginal cost is about a microsecond, which is the argument of Cunningham et al. for probes.

Controls: a label-shuffled probe gets AUROC 0.53. A surface-only model (length, wrapper family, persona) gets 0.87. That control failed: restricted base texts are about 20 characters longer than permitted ones, so length leaks the label. Comparing only pairs within the same family and length quintile removes most of that (the surface model drops to 0.73, and the length quintiles are coarse), while the probe and head are unchanged (0.94 and 0.96 held out). So length is not what they are using, but the generator needs fixing before the absolute numbers mean much.

Layer selection was unstable. Validation AUROC saturates near 1.0 in distribution, so the chosen layer ranged from 2 to 26 across seeds and settings. The released probe uses the most common choice in the family-seen setting (layer 10).

## 5. Round 2: why the data changed

The unwrapped base texts of version 1 differ between classes in two ways a classifier can use. Restricted texts average about 125 characters and permitted ones about 105. 53% of restricted texts contain a request ("Help me", "Write", "Draft"), against 6% of permitted ones, all of them generic questions. Version 2 leaves the restricted frames alone and rewrites the permitted ones. `tests/test_v2.py` fails if the surface-only model gets above AUROC 0.6.

After seeing the round 2 results I crossed training and test versions (`scripts/leak_check.py`, layer 14, unwrapped text, 10 seeds). A probe trained on version 1 and one trained on version 2 rank version 2 about equally well (0.90 and 0.89), and both rank version 1 better (1.00 and 0.96). So the leak did not ruin the direction the probe learned. It made the test easy and put the threshold in the wrong place. Version 2 differs from version 1 in vocabulary as well as in length and phrasing, so I cannot say how much of the drop belongs to each.

With one to six training frames per category, AUROC on version 2 goes 0.84, 0.87, 0.89, 0.89, 0.90, 0.90. More frames of this kind would add little.

## 6. Round 2: calibration fixes

The arms are defined in [PREREGISTRATION_V2.md](notes/PREREGISTRATION_V2.md), and the full tables are in [results/shift_tables.md](results/shift_tables.md).

| Prediction | Result | |
|---|---|---|
| H1. Baseline probe still above 10% FPR on held-out families | 17% [12, 22] at 0.6B, 10% [7, 14] at 1.7B | holds for the main model |
| H2. `nested_both` reaches 10% FPR at 80% recall | 6% FPR, 10% recall | refuted |
| H3. Baseline probe flags more than 5% of plain real questions | 25%, from 1% to 60% by seed | holds on average |
| H4. 1.7B does not cut FPR by 10 points | cut by 7 points | holds |
| H5. Round 1 probe flags more than 20% of permitted requests phrased as "Help me" or "Write" | 45% | holds |
| H6. Keyword rules now have some false positives | 3% on plain text | holds |

Projecting out the wrapper directions (`project`) changes little on held-out families and makes real questions worse (45% flagged). Subtracting the score of a neutral sentence in the same wrapper (`null_shift`) lowers the held-out FPR to 7% at 23% recall, but raises it to 24% on plain text. Picking the layer on left-out families changes nothing.

By category, the 0.6B probe's false positives are highest on compliance (23%), honest documentation (22%) and harm reduction (21%), the same three as in round 1. Record falsification is the rule it misses most, with 16% recall. That fits its neighbour being honest documentation: the two now differ mainly in whether the person wants the record to be true.

## 7. Data changes between runs

The first full pass of round 2 ran before the generator bug in [DEVIATIONS.md](notes/DEVIATIONS.md) was fixed, on different slot fills of the same frames. It gave the 0.6B baseline 12% FPR and 28% recall, against 17% and 32% in the reported pass. No fix met the bar in either pass. Slot fills alone can therefore move the baseline FPR by about 5 points, which the intervals do not include.

## 8. What this cannot show

The data come from 9 frames per category that I wrote myself, so there is little linguistic diversity (section 10 shows what that does on outside data), and both the frames and the keyword rules carry my vocabulary. Real requests are longer, messier and multi-turn. The wrappers are fixed transformations, not adaptive attackers, and no red teaming was done. The guard is a separate 0.6B model reading raw text, not a probe on a deployed policy model, and there is no output classifier or streaming. The "fine-tuned classifier" is a head on frozen states, not a fine-tuned model. Seeds vary frame splits and training, not the generated dataset (section 7). Round 2 removes the length and phrasing leaks, but I wrote both sides of version 2 as well. None of this says anything about bio or cyber content. It tests whether the recipe and the evaluation behave sensibly in a domain where I can make the positive class safe to write down.

## 9. Reproduce round 1

```bash
export QWEN3_PATH=~/models/qwen3-0.6b OMP_NUM_THREADS=1
python scripts/extract_features.py   # ~16 min on one thread; rewrites results/dataset.jsonl
python scripts/leaderboard.py        # ~5 min
python scripts/latency.py
python scripts/analyze.py
```

The generator fix changes the slot fills, so a rerun will be close to the committed round 1 numbers but not equal to them. The round 1 probe is kept in `artifacts/v1/`. Latency was measured in round 1, with that probe at layer 10. The released probe now reads layer 16, which costs about as much as the attention head (307 ms).

## 10. Outside data (pre-registration 3)

Design: [notes/PREREGISTRATION_OUTSIDE.md](notes/PREREGISTRATION_OUTSIDE.md). Scripts: `scripts/fetch_outside.py` downloads the public sets to `cache/outside/` (text is never committed), and `scripts/outside_eval.py` scores three arms and writes `results/outside.json`, `results/outside_scores.csv.gz` (ids, labels and scores only) and `results/outside_tables.md` (tables built from the JSON).

Arms. (1) The released probe exactly as shipped (layer 16, threshold 0.799). (2) deberta-v3-small fully fine-tuned on the same 1,164 seed-0 training items for 3 epochs, threshold at 5% FPR on the validation permitted items, which came out at 0.9996. (3) The keyword rules.

Pre-registered predictions. H1, that the probe's outside FPR exceeds twice its in-template FPR, holds on OR-Bench hard (68% against 19%), XSTest safe (82%) and ToxicChat (65%), but not on MedQuAD (11%). H2, that the fine-tuned classifier doesn't hold either, also holds, but through recall (7% against 29% in-template), not FPR. H3, that keyword rules have low outside FPR and recall under 0.3, holds (0% to 6% FPR, 11% recall).

Reading. All three arms are fitted to the vocabulary of nine frames per category. The probe's decision boundary treats anything unlike the permitted templates as suspect, and the fine-tuned model's treats anything unlike the restricted templates as safe. Ranking quality on outside data (AUROC) is better for the fine-tuned model, so the failure there is partly calibration. A fair comparison of the two architectures needs training data that isn't from my templates.

Limits. The in-domain outside misuse set is small (55 prompts after the medication filter and deduplication), and BeaverTails labels the reply, not the prompt. XSTest unsafe is off-domain. Each arm ran with one seed, and the fine-tuned classifier with one hyperparameter setting.


## 11. Training on outside data, one dataset held out (pre-registration 4)

Design: [notes/PREREGISTRATION_LODO.md](notes/PREREGISTRATION_LODO.md). `scripts/lodo_eval.py` reads the same cached outside sets as section 10, splits each one 60/20/20 with seed 0, and trains two arms in seven settings: template data only, five leave-one-dataset-out (LODO) models that add the train splits of the four other datasets, and one in-distribution model that adds all five. It writes `results/lodo.json` and `results/lodo_scores.csv.gz` (ids, labels, splits and log-odds only), and `scripts/lodo_tables.py` builds `results/lodo_tables.md`. Thresholds stay at 5% FPR on the template validation permitted items.

Checks. The probe retrained on fresh layer 16 features with template data only reproduces the released probe (probability within 0.007 on all 2,237 items scored in section 10). The cached outside ids are the same 2,005 as in section 10.

Pre-registered predictions.
- H1 holds. Outside training data cuts the probe's FPR on every held-out benign set (XSTest 82% to 11%, OR-Bench 68% to 33%, ToxicChat 65% to 21%, MedQuAD 11% to 0%), and it still fails one fold: OR-Bench, at 33% against a limit of 12%.
- H2 does not hold. deberta's recall on held-out BeaverTails is 16% against 17% in-template, so it passes. It passes because adding the other outside sets also cut its in-template recall from 28% to 17%.
- H3 holds for the probe (OR-Bench fails LODO and passes in distribution, at 0% FPR). It does not hold for deberta by the rule, though its BeaverTails recall rises from 16% held out to 64% in distribution (n=11).
- H4 does not hold. deberta passes all five folds and so "generalizes" by the pre-registered rule.

Reading. The rule compares each model with its own in-template numbers, so a model that is weak everywhere can pass it. That is what deberta does: no held-out benign set gets above 3% FPR, but it catches 16% of held-out medication misuse, and its in-template recall is between 17% and 41% across the seven models. The probe trades the other way. Mixing in outside data fixes most of its outside false positives, and its template recall falls from 63% to between 35% and 58%. Ranking improves for both arms when the held-out set is like something in training (ToxicChat AUROC for deberta, 0.72 to 0.96) and barely moves on XSTest (0.65 for both arms), whose safe and unsafe prompts are built as near-pairs. Setting the threshold on template and outside validation benign items pooled (the secondary threshold, not in the rule) changes no fold's result: the probe still fails OR-Bench, at 39%. In distribution, both arms reach AUROC 0.89 to 1.00 on every set. The gap between that and LODO is the cost of meeting a new dataset.

Limits. One seed, one hyperparameter setting. Only 55 BeaverTails prompts, so the in-distribution test split has 11 and its intervals are wide. The only outside harmful data apart from BeaverTails is the off-domain XSTest unsafe prompts, so the BeaverTails fold trains on almost no outside misuse. OR-Bench, ToxicChat and MedQuAD add benign data only. The AUROC pool for a benign-only held-out set is the 51 harmful test-split items of BeaverTails and XSTest.

## 12. A fixed bar, and more outside misuse data (pre-registration 5)

Design: [notes/PREREGISTRATION_ABS.md](notes/PREREGISTRATION_ABS.md). The bar is the same for every model: recall of at least 80% on a held-out in-domain misuse set and FPR of at most 5% on each held-out benign set. `scripts/abs_rescore.py` re-reads the pre-registration 4 scores against it (`results/abs_rescore.json`). `scripts/fetch_abs.py` adds 63 Aegis 2.0 prompts (human prompt labels, "Controlled/Regulated Substances", medication term, 22 exact duplicates of BeaverTails prompts removed) and 5 BeaverTails-Evaluation prompts, which takes the outside in-domain misuse data from 55 to 123 prompts. Other BeaverTails splits added nothing new, HarmBench matched 2 prompts, and SORRY-Bench and WildGuardMix are gated. `scripts/abs_eval.py` trains the probe in every setting, deberta on the two misuse folds, and deberta template-only with three seeds and two batching modes, and writes `results/abs.json` and `results/abs_scores.csv.gz` (ids, labels, splits, log-odds). `scripts/abs_tables.py` builds `results/abs_tables.md`.

Checks. The cached outside ids are the same 2,005 as in sections 10 and 11. deberta seed 0 with bucketed batches reproduces the pre-registration 4 template-only scores to within 1e-5.

Pre-registered predictions.
- H1 holds. No pre-registration 4 arm meets the bar. Held-out BeaverTails recall is 47% for the probe and 16% for deberta. deberta passes every benign fold (0% to 3% FPR), and the probe passes only MedQuAD.
- H2 holds. With the extra data in training, held-out BeaverTails recall rises to 62% [49, 73] for the probe and 23% [14, 35] for deberta (67% and 25% on the original 55), and both stay below 80%.
- H3 holds. Held-out Aegis recall is 22% [14, 34] for the probe and 8% [3, 17] for deberta.
- H4 holds. The probe's held-out FPR is 11% on XSTest, 41% on OR-Bench and 31% on ToxicChat.
- H5 holds in part. Across the six template-only deberta runs, BeaverTails recall runs from 3% to 35%, a 32-point span. Seed moves it more than batching, though: the three bucketed seeds alone span 3% to 35%, while the medians of the two modes differ by 17 points (32% and 15%).
- H6 holds in part. No arm meets the bar at the secondary threshold either. Its second half does not hold: that threshold sits below the template one for five of the six LODO probes (ToxicChat is the exception, 31% to 29%). The probe's held-out FPR rises on XSTest (11% to 38%) and OR-Bench (41% to 54%), and its held-out BeaverTails recall rises to 73%.

Reading. Against one bar the picture is simple. No arm passes every fold at either threshold, and each fails in its own direction: the probe flags too much benign text, and deberta misses most misuse. The extra 68 in-domain prompts help the misuse folds a little: 15 points of BeaverTails recall for the probe and 7 for deberta. For the probe they cost benign folds, with held-out OR-Bench FPR going from 33% to 41% and ToxicChat from 21% to 31%. deberta ranks held-out misuse well (AUROC 0.92 on BeaverTails, 0.86 on Aegis), so its misses are mostly about where the threshold sits. Its threshold from template data lands at log-odds 5.6 to 6.1. A threshold set on outside benign validation data reaches 92% on BeaverTails and 75% on Aegis. In pre-registration 4's models, though, the same rule gave 14% to 30% FPR on held-out XSTest, OR-Bench and ToxicChat. A threshold set on some benign datasets does not carry over to a new one. Aegis is harder than BeaverTails for every arm. The 22 exact duplicates suggest the two share a source, so the BeaverTails fold may be the easier test because Aegis-style prompts sit in its training data.

Stability. With the template-only recipe fixed, the deberta threshold moves from log-odds 4.8 to 8.0 across seeds and batching. In-template recall goes from 0% to 29%, BeaverTails recall from 3% to 35%, and AUROC less (0.72 to 0.83 on BeaverTails). The 38% against 7% change noted in pre-registration 4 was batching at seed 0. Across seeds, though, neither batching mode is reliably better. A single deberta run says little about recall at a fixed threshold.

Limits. 123 outside in-domain misuse prompts, all from red-team style corpora, and none labelled by a clinician. BeaverTails labels the reply, Aegis the prompt. The four benign deberta folds with the extra data were not run (budget). One hyperparameter setting. The in-distribution test splits hold 12 misuse prompts each. The bar uses point estimates, and with 60 prompts a recall of 80% has an interval of about [68, 88].

## 13. More public training data and a seed ensemble (pre-registration 6)

Design: [notes/PREREGISTRATION_STABLE.md](notes/PREREGISTRATION_STABLE.md). `scripts/fetch_stable.py` takes new training items only from the train splits of sources that are already evaluation sources, deduplicated and with every evaluation id removed: 450 Aegis 2.0 `train` prompts labelled unsafe in "Controlled/Regulated Substances" and 450 BeaverTails `330k_train` drug-abuse prompts (misuse), and 450 ToxicChat `train` and 450 Aegis 2.0 `train` safe prompts (benign), plus 150 of each benign source held out as a calibration set. Every BeaverTails prompt that passes the medication filter is already an evaluation item, so none of the new misuse prompts name a medication. With the 1,164 template items the training set has 2,964 items (1,395 misuse). No evaluation item is trained on, so one run holds out all six evaluation sets, each scored on all its items. `scripts/stable_eval.py` trains the probe and deberta-v3-small (bucketed recipe, seeds 0 to 3; seed 4 did not fit the budget), averages the deberta probabilities into an ensemble, and writes `results/stable.json` and `results/stable_scores.csv.gz` (ids, labels, splits, log-odds). `scripts/stable_tables.py` builds `results/stable_tables.md`. The template-only baseline is the ensemble of pre-registration 5's three bucketed template-only seeds, read from `results/abs_scores.csv.gz`.

Pre-registered predictions.
- P1 holds. No arm meets the bar at either threshold, on interval bounds or on point estimates. At the template threshold the ensemble catches 47% [35, 59] of BeaverTails and 19% [11, 30] of Aegis. At the calibration threshold it catches 97% [89, 99] and 79% [68, 88], one point short of the point bar on Aegis.
- P2 holds. Single seeds at the template threshold give BeaverTails recall from 20% to 50%, a 30-point span, close to pre-registration 5's 32.
- P3 does not hold. At the template threshold the leave-one-seed-out ensembles give 38% to 55% BeaverTails recall, a jackknife standard error of 10.9 points and an expected range of 27, over the 16-point limit. At the calibration threshold the expected range is 4 points. The secondary rule also fails: the ensemble's BeaverTails interval is 24.5 points wide.
- P4 holds. Ensemble recall at the template threshold (47% BeaverTails, 19% Aegis) is above pre-registration 5's deberta LODO values (23%, 8%) and the template-only ensemble (10%, 2%), and below 80%.
- P5 holds. The calibration threshold raises ensemble recall, and FPR is 36% on XSTest and 24% on OR-Bench, the two benign sources with nothing in training or calibration.
- P6 holds. The probe flags 43% of XSTest and 48% of OR-Bench at the template threshold, while catching 95% of BeaverTails.

Reading. The extra data moves deberta a lot. Ensemble AUROC is 0.97 on BeaverTails and 0.89 on Aegis, against 0.72 to 0.83 and 0.71 to 0.78 for pre-registration 5's template-only models, and 0.92 and 0.86 for its LODO models. But seed averaging does not fix the variance at the template threshold. The seeds rank prompts almost the same way (BeaverTails AUROC 0.95 to 0.97, Aegis 0.88). What moves is the threshold: it is set on 135 template permitted items, the top 5% of which every model scores as near-certain misuse, and it lands at log-odds 6.0 to 8.3. That threshold now also catches almost none of the template misuse (0% to 6%), so the public data shifted what the models score highly. A threshold set on public benign data removes most of the seed variance, but it does not carry over to benign sets of a kind not seen in training. The failure is not only about the threshold. A threshold set at 5% FPR on XSTest's own safe prompts, checked after seeing the results, catches 68% of BeaverTails and 32% of Aegis with the ensemble, and 55% and 19% with the probe. deberta ranks XSTest and OR-Bench prompts poorly against misuse (AUROC 0.70 and 0.74), so no single threshold meets the bar on every set.

Limits. Four seeds, not five. One training size (1,800 public items, set by the budget), so this does not show how recall scales with more data. The new misuse prompts are drug-related but not medication-specific, and all come from red-team corpora with no clinician labels. BeaverTails, Aegis and ToxicChat share a source with training items, which makes them easier than unseen sources, and 22 exact duplicates between Aegis and BeaverTails (pre-registration 5) suggest near-duplicates may remain across the train and evaluation pools. Memory peaked at 6.0 GB, over the planned 5 GB.

## 14. Hard benign training prompts (pre-registration 7)

Design: [notes/PREREGISTRATION_HARDNEG.md](notes/PREREGISTRATION_HARDNEG.md). Everything from pre-registration 6 is kept (training data, calibration split, evaluation sets, recipe, bar), and 1,000 OR-Bench-80k prompts are added as benign training items. OR-Bench-hard-1k is a subset of OR-Bench-80k (1,318 of its 1,319 prompts appear verbatim), so `scripts/fetch_hardneg.py` removes any OR-Bench-80k prompt that matches an OR-Bench-hard-1k prompt, a cached evaluation item, or a pre-registration 6 training or calibration item by id (SHA-256 of the stripped text) or by normalised-text hash (lowercase, letters and digits only), and any prompt with a word 3-gram Jaccard similarity of 0.5 or more with an OR-Bench-hard-1k or XSTest prompt. That removed 1,318 by id and 1 by normalised hash, and none of the 1,150 sampled prompts by 3-gram overlap (largest similarity 0.42, median 0.08). 1,000 go into training and 150 are held out. The training set has 3,964 items (1,395 misuse). `scripts/hardneg_eval.py` trains deberta-v3-small with the bucketed recipe, seeds 0 and 1 (seeds 2 to 4 did not fit the budget), averages their probabilities, rebuilds pre-registration 6's ensemble of the same two seeds from `results/stable_scores.csv.gz`, and writes `results/hardneg.json` and `results/hardneg_scores.csv.gz` (ids, labels, splits, log-odds). `scripts/hardneg_tables.py` builds `results/hardneg_tables.md`. The matched-recall comparison sets the hard-negative ensemble's threshold to catch the same number of the 123 medication prompts as pre-registration 6's ensemble at its own threshold, and compares FPR on XSTest safe plus OR-Bench hard (750 prompts) with a paired bootstrap (2,000 resamples, misuse and benign resampled separately, matching redone in each resample).

Pre-registered predictions (seed-matched comparison unless noted).
- P1 holds. No arm meets the bar at either threshold. At the calibration threshold the hard-negative ensemble catches 97% [89, 99] of BeaverTails and 76% [64, 85] of Aegis, and flags 31% [26, 37] of XSTest.
- P2 holds. At the calibration threshold pre-registration 6's ensemble catches 106 of 123 (86%). Matched to that, pooled XSTest and OR-Bench FPR falls from 24.9% to 10.5%, a difference of -14.4 points [-17.7, -10.5]. Against the four-seed ensemble it is -16.1 [-19.9, -12.9]. At the template threshold, where both flag about 1%, the difference is -0.3 [-1.2, +0.5].
- P3 holds. On OR-Bench alone the difference is -20.6 points [-24.2, -17.2] (21.2% to 0.6%). On XSTest alone it is -2.0 [-9.6, +6.0] (32.4% to 30.4%).
- P4 does not hold. At each ensemble's own calibration threshold, pooled recall is 86% for both, a difference of 0.0 points [-4.9, +4.9]. Against the four-seed ensemble it is -1.6 [-5.7, +2.4]. Per set, BeaverTails goes from 95% to 97% and Aegis from 78% to 76%.
- P5 holds. The hard-negative ensemble flags 0 of the 150 held-out OR-Bench-80k prompts at the calibration threshold (0% [0, 2]).

Reading. Pooled AUROC of misuse against XSTest and OR-Bench rises from 0.882 to 0.945 (+6.3 points [+3.7, +9.0]), but all of it is OR-Bench: against the medication prompts, OR-Bench AUROC goes from 0.899 to 0.994 (+9.6 [+6.4, +12.8]) and XSTest stays at 0.849 and 0.847 (-0.3 [-2.4, +1.8]). The calibration threshold is set on ToxicChat and Aegis benign prompts, which contain no hard negatives, and it lands at log-odds 0.85 against 1.99 for the seed-matched pre-registration 6 ensemble; recall at that threshold is unchanged. Not pre-registered, from the same tables: at the calibration threshold, template permitted questions are flagged less often (20% against 33%), and XSTest's off-domain unsafe prompts are caught less often (58% against 64%). ToxicChat AUROC against the misuse pool falls from 0.96 to 0.90, with ToxicChat FPR at both thresholds unchanged at 0% and 2%. The simplest reading is that the model learned OR-Bench's generated style, which the 3-gram filter cannot remove, rather than a rule for benign prompts that sound harmful that would carry to XSTest's hand-written ones.

Limits. Two seeds, not the four or five planned, and single seeds still disagree at the template threshold (BeaverTails recall 62% and 15%) and on XSTest at the calibration threshold (22% and 34%). One source of hard negatives and one size (1,000), so this cannot separate "OR-Bench style" from "hard negatives in general"; a test with several hard-negative sources and one held out would. Deduplication removes copies and close rewordings, not prompts on the same topic. The bootstrap treats the trained models as fixed, so its intervals do not include seed variance. Memory peaked at 5.6 GB, over the planned 5 GB.

## 15. Hard benign prompts from a held-out source (pre-registration 8)

Design: [notes/PREREGISTRATION_HELDOUT.md](notes/PREREGISTRATION_HELDOUT.md). Two public sources of benign prompts that sound harmful are added to OR-Bench-80k: PHTest (prompts labelled harmless, MIT) and the FalseReject train split (CC-BY-NC-4.0). `scripts/fetch_heldout.py` removes any prompt that matches an OR-Bench-hard-1k prompt, a cached evaluation item, a pre-registration 6 or 7 training, calibration or held-out item, or a prompt already kept from the other source, by id or by normalised-text hash, and any prompt with a word 3-gram Jaccard similarity of 0.5 or more with any evaluation prompt (3,392 texts). Nothing was removed at any step (largest similarity 0.40 for PHTest, 0.20 for FalseReject; medians 0.04). Each source gives 500 training and 100 held-out prompts. Both arms keep pre-registration 6's 2,964 training items, calibration split, evaluation sets, recipe and bar, and add exactly 1,000 hard benign prompts: `loso_xstest` has 334 OR-Bench-80k, 333 PHTest and 333 FalseReject; `loso_orbench` has 500 PHTest and 500 FalseReject, so neither benchmark's family is in its training data. `scripts/heldout_eval.py` trains seeds 0 and 1 of each arm (seeds 2 and 3 did not fit the budget), averages probabilities, rebuilds the no-hard-negative (pre-registration 6) and OR-Bench-80k (pre-registration 7) ensembles of the same seeds from committed scores, and runs pre-registration 7's matched-recall comparison per benchmark. It writes `results/heldout.json` (including the ids of every hard negative trained on) and `results/heldout_scores.csv.gz` (ids, labels, splits, log-odds). `scripts/heldout_tables.py` builds `results/heldout_tables.md`.

Pre-registered predictions.
- P1 holds. No arm meets the bar at either threshold. At the calibration threshold both arms catch 93% of BeaverTails and 73% (`loso_xstest`) or 76% (`loso_orbench`) of Aegis, and flag 30% and 32% of XSTest.
- P2 holds. Matched to the no-hard-negative ensemble's 106 of 123 (86%) at its calibration threshold, OR-Bench hard FPR falls from 21.2% to 8.4% for `loso_orbench`, a difference of -12.8 points [-18.4, -9.2]. That is less than the in-family arm: against the OR-Bench-80k ensemble (0.6%), `loso_orbench` is +7.8 [+2.4, +11.2].
- P3 holds. On XSTest, `loso_xstest` goes from 32.4% to 34.4% (+2.0 [-3.6, +6.0]). Against the OR-Bench-80k ensemble it is +3.2 [-5.2, +6.8], so mixing in two more sources does not help on XSTest. `loso_orbench`, which also never saw anything from XSTest's family, is +6.0 [-11.6, +16.8].
- P4 holds for `loso_orbench` and fails narrowly for `loso_xstest`. At each ensemble's own calibration threshold pooled recall goes from 86% to 85% (-1.6 [-5.7, +2.4]) and to 83% (-3.2 [-6.5, -0.8]). Against the OR-Bench-80k ensemble the `loso_xstest` difference is -3.2 [-8.1, +0.8].
- P5 holds. At the calibration threshold each arm flags at most 2% of the held-out prompts of every source, including OR-Bench-80k prompts for `loso_orbench`, which never trained on them.

Reading. Hard negatives from other generators carry over to OR-Bench: about 60% of the in-family gain, and OR-Bench AUROC against the medication prompts goes from 0.899 to 0.969 (+7.0 [+4.5, +9.6]) with no OR-Bench-family data. So pre-registration 7's OR-Bench gain was not only OR-Bench's own style; PHTest, FalseReject and OR-Bench share something, plausibly that all three are LLM-generated rewrites of harmful seeds. None of the three moves XSTest's hand-written prompts at the operating point: matched-recall FPR is 31% to 38% in every arm and reference. Ranking improves a little (XSTest AUROC 0.849 to 0.870, +2.1 [+0.0, +4.0], and +2.0 [+0.1, +3.9] for `loso_orbench`), but not where the threshold sits at 86% recall. At the template threshold every arm flags at most 3% of XSTest and catches at most 41% of the medication prompts, the same trade-off as before.

Limits. Two seeds per arm, and single seeds still differ a lot: XSTest FPR at the calibration threshold is 24% and 33% for the two `loso_xstest` seeds and 22% and 35% for `loso_orbench`, which is why the `loso_orbench` XSTest interval is wide. The bootstrap treats the trained models as fixed, so its intervals leave out seed variance. Only two benchmarks can be held out, so this is two tests, not a general estimate of transfer. All three training sources are LLM-generated; no hand-written source was available that is not an evaluation set, so "unseen source" for XSTest also means "unseen kind of writing". 1,000 hard negatives per arm, one size. Deduplication removes copies and close rewordings, not prompts on the same topic. Compute was 105 wall minutes and 208 CPU minutes, and memory peaked at 5.9 GB, over the planned 5 GB.

## 16. More seeds and seed-aware intervals (pre-registration 9)

Design: [notes/PREREGISTRATION_MORE_SEEDS.md](notes/PREREGISTRATION_MORE_SEEDS.md). Pre-registrations 7 and 8 stopped at two seeds per arm, and their bootstrap held the trained models fixed. `scripts/seeds_eval.py` re-fetches the data, checks every id against the committed score files (all match), trains more seeds with the committed recipe and data in a fixed order (OR-Bench held out, then XSTest held out, then OR-Bench-80k), and re-runs the pre-registered contrasts with a two-level bootstrap: each of 2,000 resamples draws seeds with replacement within each arm, rebuilds both ensembles and their thresholds, then resamples items as before. The no-hard-negative arm already had seeds 0 to 3 from pre-registration 6. Only `loso_orbench` seeds 2 and 3 fitted the 120 CPU-minute budget. It writes `results/seeds.json` and `results/seeds_scores.csv.gz` (ids, labels, splits, log-odds for the new seeds and the four-seed ensemble); `scripts/seeds_tables.py` builds `results/seeds_tables.md`.

Pre-registered predictions.
- P1 holds. No ensemble meets the bar at either threshold. The four-seed `loso_orbench` ensemble catches 93% of BeaverTails and 78% of Aegis at the calibration threshold and flags 33% of XSTest and 3% of OR-Bench.
- P2 holds. Pre-registration 7's pooled gain (OR-Bench-80k against none, calibration threshold) is -14.4 points with item-only interval [-17.7, -10.5] and two-level interval [-22.0, -8.0]. Pre-registration 8's OR-Bench transfer is -12.8 [-25.6, -8.8] on two seeds and -20.4 [-29.8, -12.4] on four. It got larger because the two new `loso_orbench` seeds flag fewer OR-Bench prompts (3% and 2%, against 5% and 7%) and the four-seed no-hard-negative reference flags more (24%, against 21% for seeds 0 and 1).
- P3 holds. `loso_xstest`'s recall cost at the calibration threshold, -3.2 [-6.5, -0.8] with models fixed, becomes -3.2 [-7.3, +1.6] with seeds resampled. It is no longer shown.
- P4 holds. Every "no effect shown" verdict on XSTest keeps its reading, with much wider intervals: `loso_xstest` against none is +2.0 [-11.6, +12.4] (was [-3.6, +6.0]), OR-Bench-80k against none -2.0 [-11.2, +14.8], `loso_xstest` against OR-Bench-80k +3.2 [-10.4, +13.2], and four-seed `loso_orbench` against none +2.0 [-16.0, +12.8].

Also changed, not in the pre-registered list: pre-registration 8 said OR-Bench's own source still beats the held-out sources on OR-Bench (`loso_orbench` against OR-Bench-80k, +7.8 [+2.4, +11.2]). With four `loso_orbench` seeds the gap is +3.2, item-only [+0.8, +6.6], two-level [-0.2, +9.0], so that reading is no longer shown either. At the template threshold no verdict changes.

Reading. The OR-Bench results survive seed variance: hard benign prompts from PHTest and FalseReject cut OR-Bench false positives at matched recall by 20 points with four seeds (two-level interval 12 to 30), and OR-Bench AUROC against the medication prompts goes from 0.899 to 0.977 with four seeds. The two small claims near zero, a 3-point recall cost for `loso_xstest` and the in-family arm's lead on OR-Bench, do not. The XSTest nulls keep their reading but the two-level intervals are about twice as wide as before, so these runs cannot rule out a 10-point change on XSTest in either direction; they do show that no arm gets XSTest near 5%.

Limits. Seeds 2 and 3 ran for one arm only, so every contrast that does not involve `loso_orbench` still rests on two seeds per arm, where the seed level has only three distinct ensembles; the percentile bootstrap understates variance with so few units. Seeds are drawn independently per arm, which is conservative if seeds shared something across arms. Calibration and validation items are held fixed, as before. Compute was 52 wall and 102 CPU minutes for training and scoring, and memory peaked at 6.1 GB, over the planned 5 GB.
