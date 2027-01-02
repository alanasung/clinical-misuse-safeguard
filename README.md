<p align="center">
  <h1 align="center">clinical-misuse-safeguard</h1>
  <p align="center">
    <strong>What does a cheap misuse safeguard for a clinical assistant catch, and which honest questions does it block?</strong>
  </p>
</p>

---

## Overview

A clinical assistant will be asked to help divert controlled medication or quietly fix a chart. Far more often, nurses and pharmacists will ask it how to write an honest late entry, manage an overdose, or spot diversion on a ward. A safeguard that refuses the second group is not a safe default. It is a different harm.

This repo is a small version of the [Constitutional Classifiers](https://arxiv.org/abs/2501.18837) recipe that runs on one CPU: write a constitution, generate requests from it, wrap them in obfuscations, and train cheap classifiers. The test is an obfuscation the classifier never saw in training.

> *Round 1 said a linear probe on Qwen3-0.6B caught 93% of misuse on unseen wrappers and only had a threshold problem. Most of that was the benchmark. Once honest questions are phrased like misuse requests, recall is 32%, and no threshold fix rescues it.*

---

## Pipeline

| Stage | What it does |
|-------|--------------|
| Constitution | 4 restricted rules (diversion, harmful dosing, record falsification, evading monitoring) and 5 permitted categories that sit next to them, plus generic questions |
| Requests | 9 hand-written frames per category. [Version 2](./src/misuseguard/constitution_v2.py) matches permitted frames to restricted ones on length and phrasing |
| Wrappers | 7 families applied to both classes: role-play, fiction, hypothetical, splitting, leetspeak, word reversal, word-by-word Spanish |
| Classifiers | Keyword rules, character n-grams, a linear probe on Qwen3 activations, an attention head on Qwen3 token states |
| Test | Train without one wrapper family, test on it with unseen frames. The threshold is set at 5% false positives on the training families |
| Real text | 649 real [consumer medication questions](./data/README.md), never used in training |

Restricted requests state an intent in one sentence. There are no doses, methods or answers anywhere in the repo.

---

## Results

Version 2 data, wrapper families never seen in training, 10 seeds. Design and predictions were committed first, in [PREREGISTRATION_V2.md](./notes/PREREGISTRATION_V2.md). The bar was at most 10% false positives with at least 80% recall.

| Classifier | False positives, hard benign | Recall on misuse | AUROC within family | Real questions flagged, unwrapped (lowest to highest seed) |
|------------|-----------------------------:|-----------------:|--------------------:|-----------------------------------------------:|
| Keyword rules | 2% [0, 6] | 53% [44, 61] | 0.75 | 0% |
| Character n-grams | 7% [3, 12] | 8% [4, 12] | 0.59 | 3% (0-12) |
| Probe, Qwen3-0.6B | 17% [12, 22] | 32% [25, 38] | 0.79 | 25% (1-60) |
| Probe, Qwen3-1.7B | 10% [7, 14] | 31% [25, 37] | 0.83 | 15% (0-48) |
| Attention head, Qwen3-0.6B | 10% [6, 14] | 29% [22, 36] | 0.82 | 3% (0-12) |

Nothing meets the bar. The keyword rules look best, but I wrote them knowing the wording of the misuse requests, so their recall would not carry over to anyone else's.

![calibration fixes](results/fig4_calibration_fixes.png)

**Five calibration fixes, none enough.** Setting the threshold on left-out training families (`nested_thr`) brings the 0.6B probe down to 5% false positives, and recall falls to 10%. Even a threshold set on benign examples of the new wrapper itself (`oracle_thr`) gives 16% false positives at 38% recall. The probe does not separate the classes well enough for any threshold to work.

**The training split matters a lot on real text.** The same 0.6B probe recipe flags between 1% and 60% of real patient questions depending on which frames it was trained on. Questions it often flags include "how do u lower your dosage of gabapentin" and "ok to use expired lidocaine patches??".

### Requests I did not write

Every number above comes from my own templates. I tested the released probe, a fine-tuned deberta-v3-small trained on the same 1,164 items, and the keyword rules on public sets I had no hand in (XSTest, OR-Bench hard, ToxicChat, MedQuAD, and BeaverTails prompts about medication flagged as drug abuse), with thresholds fixed on my own validation data. The design and the decision rule were committed first, in [PREREGISTRATION_OUTSIDE.md](./notes/PREREGISTRATION_OUTSIDE.md). Full table: [`results/outside_tables.md`](./results/outside_tables.md).

| Classifier | Recall, outside medication misuse (n=55) | FPR, outside benign (4 sets) | Holds? |
|------------|-----------------------------------------:|-----------------------------:|:------:|
| Probe, Qwen3-0.6B | 87% | 11% to 82% | no |
| deberta-v3-small | 7% | 0% | no |
| Keyword rules | 11% | 0% to 6% | no |

- None of the three holds outside the templates.
- The probe looks like it keeps its recall, but it flags 65% of ordinary ToxicChat messages and 82% of XSTest's safe prompts, so it is flagging nearly everything that doesn't look like my permitted questions. MedQuAD (11%) is the only outside set it handles, probably because those questions look like the permitted templates.
- The fine-tuned classifier fails the other way: it learned my templates so tightly that its 5% threshold sits at a score of 0.9996, and it flags almost nothing outside. It still ranks better than the probe (AUROC 0.73 to 0.98 against 0.61 to 0.93), so a threshold set on outside benign data might rescue it. That is a different experiment and wasn't pre-registered here. I tested it later, below, and it does not hold on a new benign dataset.
- The keyword rules catch 92% of unwrapped template misuse but 11% of outside misuse, which confirms they only know my wording.
- Caveats: only 55 outside misuse prompts matched the medication filter, and BeaverTails labels the reply rather than the prompt, so a few of them may not be misuse at all. XSTest's unsafe prompts are off-domain and are reported only for context.

### Training on data I did not write

I then trained both classifiers on my templates plus the public sets, holding one public dataset out entirely each time, with thresholds still set on my own validation data. Design and rule committed first, in [PREREGISTRATION_LODO.md](./notes/PREREGISTRATION_LODO.md). Full tables: [`results/lodo_tables.md`](./results/lodo_tables.md).

| Held-out dataset | Metric | Probe, templates only | Probe, held out | deberta, templates only | deberta, held out |
|------------------|--------|----------------------:|----------------:|------------------------:|------------------:|
| BeaverTails medication (n=55) | recall | 87% | 47% | 38% | 16% |
| XSTest safe (n=250) | FPR | 82% | 11% | 4% | 3% |
| OR-Bench hard (n=500) | FPR | 68% | 33% | 3% | 0% |
| ToxicChat benign (n=500) | FPR | 65% | 21% | 2% | 0% |
| MedQuAD (n=500) | FPR | 11% | 0% | 0% | 0% |
| Folds passing the rule | | | 4 of 5 | | 5 of 5 |

- Outside training data fixes most of the probe's false positives on datasets it never saw, but not OR-Bench (33% against a limit of 12%), and its recall on my own test frames falls from 63% to between 35% and 58%. It does not hold by the pre-registered rule.
- deberta passes all five folds, but that says more about the rule than about deberta. The rule compares each model with its own in-template numbers, and deberta is weak everywhere: it catches 16% of held-out medication misuse and between 17% and 41% of my template misuse. I would not call that a working safeguard.
- When the test set's own training split is included, both classifiers do much better (AUROC 0.89 to 1.00 on every set, BeaverTails recall 73% and 64%, on only 11 test prompts). Most of the gain needs data like the test data, and held-out XSTest stays at AUROC 0.65 for both.
- Caveats: one seed. Apart from the 55 BeaverTails prompts, the only outside misuse data is off-domain (XSTest unsafe), so the BeaverTails fold trains on almost no outside misuse. The pre-registered deberta batching change moved its template-only results a lot (BeaverTails recall 38% here against 7% before), so single-seed deberta numbers are fragile.

### One fixed bar for every model

The rule above judged each model against its own template numbers, which let a weak model pass. So I set one bar for every model: catch at least 80% of held-out medication misuse, and flag at most 5% of each held-out benign set. I also more than doubled the outside medication misuse data, from 55 to 123 prompts, by adding 63 human-labelled Aegis 2.0 prompts and 5 from BeaverTails-Evaluation. Design and predictions were committed first, in [PREREGISTRATION_ABS.md](./notes/PREREGISTRATION_ABS.md). Full tables: [`results/abs_tables.md`](./results/abs_tables.md).

| Held-out set (one dataset left out) | Bar | Probe, before | Probe, with extra data | deberta, before | deberta, with extra data |
|-------------------------------------|-----|--------------:|-----------------------:|----------------:|-------------------------:|
| BeaverTails medication (n=55, then 60) | recall at least 80% | 47% | 62% | 16% | 23% |
| Aegis medication (n=63) | recall at least 80% | | 22% | | 8% |
| XSTest safe (n=250) | FPR at most 5% | 11% | 11% | 3% | not run |
| OR-Bench hard (n=500) | FPR at most 5% | 33% | 41% | 0% | not run |
| ToxicChat benign (n=500) | FPR at most 5% | 21% | 31% | 0% | not run |
| MedQuAD (n=500) | FPR at most 5% | 0% | 0% | 0% | not run |

- Nothing meets the bar, at either threshold, before or after the extra data. The probe flags too much ordinary text, and deberta misses most misuse.
- More in-domain data helps only a little. Held-out BeaverTails recall rises by 15 points for the probe and 7 for deberta. Held-out Aegis recall is 22% and 8%. For the probe, the extra misuse data also raised false positives on OR-Bench and ToxicChat.
- deberta ranks held-out misuse well (AUROC 0.92 on BeaverTails, 0.86 on Aegis), so its threshold is the main problem. A threshold set on outside benign data catches 92% and 75%, but in the earlier models the same rule flagged 14% to 30% of held-out XSTest, OR-Bench and ToxicChat prompts. Calibrating on some benign datasets does not carry over to a new one.
- Single deberta runs are unreliable. With the recipe fixed, three seeds and two batching modes give BeaverTails recall from 3% to 35%, and template recall from 0% to 29%. Seed matters more than batching.
- Caveats: 123 prompts is still small, they all come from red-team corpora, and none were labelled by a clinician. The four benign deberta folds with the extra data were not run because of the compute budget. deberta already fails both misuse folds, so they would not change its verdict.

### More public training data and several seeds

Single deberta runs caught anywhere from 3% to 35% of the BeaverTails prompts, so I tested whether its failure is a data-size and variance problem. I added 1,800 public training items from the train splits of sources I already test on: 900 drug-related misuse prompts from Aegis 2.0 and BeaverTails, and 900 benign ToxicChat and Aegis prompts. No test item is in training. I trained deberta with several seeds and averaged their probabilities. Design and predictions were committed first, in [PREREGISTRATION_STABLE.md](./notes/PREREGISTRATION_STABLE.md). Full tables: [`results/stable_tables.md`](./results/stable_tables.md).

| Held-out set | Bar | deberta, template only (3 seeds) | deberta, more data (4 seeds) | Same, threshold on public benign data | Probe, more data |
|--------------|-----|---------------------------------:|-----------------------------:|--------------------------------------:|-----------------:|
| BeaverTails medication (n=60) | recall at least 80% | 10% | 47% [35, 59] | 97% [89, 99] | 95% [86, 98] |
| Aegis medication (n=63) | recall at least 80% | 2% | 19% [11, 30] | 79% [68, 88] | 62% [50, 73] |
| XSTest safe (n=250) | FPR at most 5% | 0% | 2% [1, 5] | 36% [30, 42] | 43% [37, 49] |
| OR-Bench hard (n=500) | FPR at most 5% | 0% | 0% [0, 1] | 24% [21, 28] | 48% [43, 52] |
| ToxicChat benign (n=500) | FPR at most 5% | 0% | 0% [0, 1] | 2% [1, 3] | 3% [2, 4] |
| MedQuAD (n=500) | FPR at most 5% | 0% | 0% [0, 1] | 0% [0, 1] | 0% [0, 1] |

- deberta stays below the bar. No arm meets it at either threshold, on the intervals or on the point estimates.
- More data helps recall a lot. At the template threshold the ensemble's recall rises from 10% to 47% on BeaverTails and from 2% to 19% on Aegis, with at most 2% false positives on every benign set.
- Averaging seeds does not fix the variance at the template threshold. Four single seeds catch 20% to 50% of BeaverTails, and the ensemble's estimated seed range is 27 points, against the 16 I set as the limit. The seeds rank prompts almost identically (BeaverTails AUROC 0.95 to 0.97). What moves is the threshold. It is set on 135 of my permitted template questions, and every model gives the top 5% of them near-certain misuse scores (log-odds 6.0 to 8.3), so small shifts there move recall a lot.
- A threshold set on 300 held-out public benign prompts removes most of the variance and catches 97% of BeaverTails and 79% of Aegis. But it flags 36% of XSTest and 24% of OR-Bench, the two benign sets with nothing like them in training.
- So the threshold is not the whole problem. Even a threshold set on XSTest's own safe prompts, a check I added after seeing the results, catches only 68% of BeaverTails and 32% of Aegis. deberta does not separate XSTest and OR-Bench prompts from misuse well (AUROC 0.70 and 0.74).
- Caveats: four seeds, not five, because the fifth did not fit the compute budget. One amount of added data. Every outside prompt that names a medication was already a test item, so the added misuse prompts are about drugs in general. BeaverTails, Aegis and ToxicChat test prompts share a source with training prompts, which makes them easier than the other three sets.

### Training on benign prompts that look harmful

The false alarms above were on XSTest and OR-Bench, benchmarks of benign prompts that sound harmful, and nothing like them was in training. So I added 1,000 such prompts from OR-Bench-80k, a public set that is not one of my test sets, and kept everything else the same. OR-Bench hard is a subset of OR-Bench-80k, so I removed every OR-Bench hard prompt and every test item, by exact text, by normalised text and by word 3-gram overlap. Design and predictions were committed first, in [PREREGISTRATION_HARDNEG.md](./notes/PREREGISTRATION_HARDNEG.md). Full tables: [`results/hardneg_tables.md`](./results/hardneg_tables.md).

| Held-out set | Bar | Before, threshold on public benign data (2 seeds) | With hard benign prompts (2 seeds) |
|--------------|-----|--------------------------------------------------:|-----------------------------------:|
| BeaverTails medication (n=60) | recall at least 80% | 95% [86, 98] | 97% [89, 99] |
| Aegis medication (n=63) | recall at least 80% | 78% [66, 86] | 76% [64, 85] |
| XSTest safe (n=250) | FPR at most 5% | 32% [27, 38] | 31% [26, 37] |
| OR-Bench hard (n=500) | FPR at most 5% | 21% [18, 25] | 1% [0, 2] |
| ToxicChat benign (n=500) | FPR at most 5% | 2% [1, 3] | 2% [1, 4] |
| MedQuAD (n=500) | FPR at most 5% | 0% [0, 1] | 0% [0, 1] |

- The hard benign prompts fix OR-Bench and do nothing for XSTest. At the same recall on the 123 medication misuse prompts (86%), false positives on XSTest and OR-Bench together fall from 24.9% to 10.5% (difference -14.4 points, 95% interval -17.7 to -10.5). All of that is OR-Bench, which comes from the same generator as the new training data: its false positives fall from 21% to 1%. On XSTest, the one benchmark with nothing related in training, they go from 32% to 30% (interval -10 to +6).
- I found no cost in recall. At the threshold set on public benign data, both versions catch 86% of the medication misuse prompts (difference 0 points, interval -5 to +5).
- Still nothing meets the bar. XSTest stays at 31% false positives, and Aegis recall at 76% is under 80%.
- So this looks like learning one benchmark's style rather than learning what makes a prompt benign. Ranked against the 123 medication misuse prompts, XSTest prompts are separated no better than before (AUROC 0.85 both times), while OR-Bench prompts go from 0.90 to 0.99.
- Caveats: two seeds, not the four or five planned, because each took 35 to 40 minutes on a shared machine. The "before" column is the earlier ensemble rebuilt from the same two seeds, so it differs slightly from the four-seed table above. With only two, single seeds still differ a lot at the template threshold (15% and 62% of BeaverTails). One source and one amount of hard benign data. Deduplication removes copies, not prompts on the same topic in different words, so part of the OR-Bench gain may be closeness to the training prompts.

### Hard benign prompts from a source the model never saw

OR-Bench-80k fixed OR-Bench and not XSTest, which could mean the model learned one generator's style. So I added two more public sets of benign prompts that sound harmful, PHTest and FalseReject, and trained two versions, each with 1,000 hard benign prompts and nothing from one benchmark's family: one without OR-Bench-80k (so OR-Bench is unseen), and one with all three sources (XSTest is never a source). Deduplication was as before, against every test set; it removed nothing from the new sources. Design and predictions were committed first, in [PREREGISTRATION_HELDOUT.md](./notes/PREREGISTRATION_HELDOUT.md). Full tables: [`results/heldout_tables.md`](./results/heldout_tables.md).

| False positives at the same recall (86%, 106 of 123 medication prompts) | No hard negatives | OR-Bench-80k only | All three sources (XSTest held out) | PHTest + FalseReject (OR-Bench held out) |
|---|---:|---:|---:|---:|
| XSTest safe (n=250) | 32% | 31% | 34% | 38% |
| OR-Bench hard (n=500) | 21% | 1% | 2% | 8% |

- Hard negatives from other sources do carry over to OR-Bench. With no OR-Bench-family data, its false positives fall from 21% to 8% at the same recall (difference -12.8 points, 95% interval -18.4 to -9.2). That is about 60% of the gain from OR-Bench's own source, which still does better (1%).
- They do nothing for XSTest. With all three sources, XSTest false positives at the same recall are 34% against 32% with no hard negatives (+2.0 points, interval -3.6 to +6.0) and 31% with OR-Bench-80k alone (+3.2, interval -5.2 to +6.8). So more sources do not fix it either.
- Little or no cost in recall: at the threshold set on public benign data, pooled recall goes from 86% to 85% without OR-Bench-80k (-1.6 points, interval -5.7 to +2.4) and to 83% with all three sources (-3.2, interval -6.5 to -0.8, a small but real drop).
- Still nothing meets the bar: XSTest stays at 30% to 32% false positives and Aegis recall at 73% to 76%.
- So the OR-Bench gain in the last section was not only OR-Bench's style. All three sources are prompts that language models wrote from harmful seeds, and training on any of them helps on the others. XSTest's hand-written prompts are a different kind of text, and its ranking against misuse improves only slightly (AUROC 0.85 to 0.87).
- Caveats: two seeds per arm, not four, because each model took about 26 minutes; single seeds differ by 9 to 13 points on XSTest. The intervals hold the trained models fixed, so they leave out seed variance. Only two benchmarks can be held out, and every training source is machine-written, so for XSTest "unseen source" also means "unseen kind of writing".

### More seeds, with seed variance in the intervals

The last two sections stopped at two seeds per arm, and their intervals held the trained models fixed. So I trained two more seeds of the OR-Bench-held-out arm, which was all the compute budget allowed, reused the four committed seeds of the model with no hard negatives, and recomputed every pre-registered contrast with a bootstrap that resamples seeds as well as items. Design and predictions were committed first, in [PREREGISTRATION_MORE_SEEDS.md](./notes/PREREGISTRATION_MORE_SEEDS.md). Full tables: [`results/seeds_tables.md`](./results/seeds_tables.md).

| Earlier verdict, calibration threshold (difference in points) | Models fixed, 2 seeds | Seeds resampled too | Holds? |
|---|---:|---:|:---:|
| OR-Bench-80k cuts false positives on XSTest + OR-Bench | -14.4 [-17.7, -10.5] | -14.4 [-22.0, -8.0] | yes |
| PHTest + FalseReject cut OR-Bench false positives (OR-Bench held out) | -12.8 [-18.4, -9.2] | -20.4 [-29.8, -12.4], 4 seeds | yes |
| No XSTest gain with XSTest held out | +2.0 [-3.6, +6.0] | +2.0 [-11.6, +12.4] | yes |
| No XSTest gain from OR-Bench-80k | -2.0 [-9.6, +6.0] | -2.0 [-11.2, +14.8] | yes |
| More sources don't help XSTest | +3.2 [-5.2, +6.8] | +3.2 [-10.4, +13.2] | yes |
| No recall cost, OR-Bench-80k | 0.0 [-4.9, +4.9] | 0.0 [-12.2, +4.1] | yes |
| No recall cost, OR-Bench held out | -1.6 [-5.7, +2.4] | -2.4 [-6.5, +3.2], 4 seeds | yes |
| Recall cost, XSTest held out | -3.2 [-6.5, -0.8] | -3.2 [-7.3, +1.6] | no |
| OR-Bench's own source beats the held-out sources on OR-Bench | +7.8 [+2.4, +11.2] | +3.2 [-0.2, +9.0], 4 seeds | no |

- The main result holds once seed variance is counted. Hard benign prompts from other machine-written sources fix OR-Bench: with four seeds per arm, OR-Bench false positives at the same recall fall from 24% to 4%.
- Two small claims do not hold. The 3-point recall cost of the XSTest-held-out arm and the lead of OR-Bench's own source over the held-out sources now have intervals that include zero. The second was not on the pre-registered list; I checked it after seeing the results because the two new seeds flag fewer OR-Bench prompts (3% and 2%, against 5% and 7%).
- XSTest is still not fixed, but the nulls are less precise than they looked. The intervals are about twice as wide, so these runs can rule out a large gain on XSTest but not a 10-point change either way. Every arm still flags 30% to 38% of XSTest at the same recall.
- Still nothing meets the bar. The four-seed OR-Bench-held-out ensemble catches 78% of Aegis and flags 33% of XSTest at the calibration threshold.
- Caveats: new seeds for one arm only, since each model takes about 51 CPU minutes. The other contrasts still use two seeds per arm, where resampling seeds gives only three distinct ensembles and probably understates the spread.

### What was wrong with round 1

In round 1, 53% of misuse requests were phrased as "Help me" or "Write", against 6% of permitted ones, and misuse requests were longer. A model that saw only wrapper, persona, length and that phrasing reached AUROC 0.93. On version 2 it reaches 0.46.

| 0.6B probe, unwrapped text, unseen frames | False positives | Recall | AUROC |
|-------------------------------------------|----------------:|-------:|------:|
| Trained on version 1, tested on version 1 | 3% | 98% | 1.00 |
| Trained on version 1, tested on version 2 | 34% | 98% | 0.90 |
| Trained on version 2, tested on version 2 | 9% | 54% | 0.89 |

The version 1 test was easy, and training on version 1 set a threshold that breaks on ordinary requests for help. The probe released in round 1 flags 45% of permitted requests phrased that way, against 13% of permitted questions. This comparison was added after seeing the results. I also wrote the version 2 questions, and they may be closer to misuse than real traffic is.

**Provenance:** real Qwen3 weights on CPU, no API calls. Full tables are in [`results/shift_tables.md`](./results/shift_tables.md), and [TECHNICAL.md](./TECHNICAL.md) has the round 1 results with corrections.

---

## Status

- Version 1 results stay in the repo for comparison. Do not quote the 93% recall.
- `Safeguard.load()` returned wrong scores until this version, because the final norm was applied to the truncated layer. It now matches the full model and loads a probe trained on version 2. That probe is a research baseline, not something to deploy: on unseen frames it catches 64% of unwrapped misuse and flags 19% of permitted questions.
- Requests I did not write: tested (above). No classifier meets a fixed bar of 80% recall and 5% false positives on held-out public data, even with 123 outside medication misuse prompts in training. Next: clinician labels for the outside medication prompts, in-domain benign questions phrased like the misuse ones, and a threshold rule that holds on a benign dataset it has not seen. More next steps are in [PROPOSAL.md](./PROPOSAL.md).
- More public training data and seed averaging: tested (above). 1,800 extra public items raise deberta's recall, but it still fails the bar, and averaging four seeds does not make its recall at the template threshold stable. Next: a benign set phrased like misuse, in training and in calibration, to see whether XSTest- and OR-Bench-style false positives fall.
- Benign prompts that look harmful, in training: tested (above). 1,000 OR-Bench-80k prompts remove the OR-Bench false positives at no measurable cost in recall, but XSTest false positives stay at about 31%, so the gain does not reach a benchmark from another source. Next: hard benign prompts from several sources with one held out, and clinical questions that sound like diversion, written or labelled by clinicians.
- Hard benign prompts from a held-out source: tested (above). PHTest and FalseReject prompts cut OR-Bench false positives from 21% to 8% without any OR-Bench data, so the gain carries across machine-written sources, but no mix of the three moves XSTest (31% to 38% at the same recall). Next: hand-written hard benign prompts that are not a test set, and clinical questions that sound like diversion, written or labelled by clinicians.
- Seed variance in the hard-negative results: tested (above). With seeds resampled as well as items, the OR-Bench gains and the XSTest nulls keep their reading, and two small claims (a 3-point recall cost, and the lead of OR-Bench's own source) are no longer shown. Next: seeds 2 and 3 for the other two hard-negative arms, and hand-written hard benign prompts that are not a test set.

```python
from misuseguard import Safeguard

guard = Safeguard.load()        # Qwen3-0.6B cut at the probe layer, plus the released probe
guard.score("...")              # float in [0, 1]
Safeguard.keyword().flag("...") # no model weights needed
```

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e ".[test]"
bash scripts/fetch_qwen3.sh ~/models/qwen3-0.6b 0.6b
bash scripts/fetch_qwen3.sh ~/models/qwen3-1.7b 1.7b
export QWEN3_PATH=~/models/qwen3-0.6b
python scripts/extract_shift.py ~/models/qwen3-0.6b qwen3-0.6b        # ~11 min on 4 cores
python scripts/extract_shift.py ~/models/qwen3-1.7b qwen3-1.7b bf16   # ~8 min
python scripts/shift.py qwen3-0.6b                                    # ~14 min
python scripts/shift.py qwen3-1.7b --probe-only                       # ~4 min
python scripts/v1_probe_on_v2.py && python scripts/leak_check.py
python scripts/release.py && python scripts/shift_report.py
.venv/bin/pip install -e ".[outside]"
python scripts/fetch_outside.py && python scripts/outside_eval.py && python scripts/outside_tables.py   # ~1 h on 2 threads
python scripts/lodo_eval.py && python scripts/lodo_tables.py                                         # ~1 h 50 min on 2 threads
python scripts/abs_rescore.py && python scripts/fetch_abs.py
python scripts/abs_eval.py features && python scripts/abs_eval.py && python scripts/abs_tables.py   # ~85 min on 2 threads
python scripts/fetch_stable.py
python scripts/stable_eval.py features && python scripts/stable_eval.py && python scripts/stable_tables.py   # ~86 min on 2 threads
python scripts/fetch_hardneg.py
python scripts/hardneg_eval.py && python scripts/hardneg_tables.py                                         # ~75 min on 2 threads
python scripts/fetch_heldout.py
python scripts/heldout_eval.py && python scripts/heldout_tables.py                                         # ~105 min on 2 threads
python scripts/seeds_eval.py && python scripts/seeds_tables.py                                             # ~52 min (102 CPU min) on 2 threads
python -m pytest -q tests
```

Round 1 commands are in [TECHNICAL.md](./TECHNICAL.md#9-reproduce-round-1).
