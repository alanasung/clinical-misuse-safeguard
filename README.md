# What does a cheap misuse safeguard for a clinical assistant actually cost?

A clinical assistant will be asked to help divert controlled medication or quietly fix a chart. It will also be asked, far more often, by nurses and pharmacists how to manage an overdose, how to write an honest late entry, or how a ward spots diversion. In medicine a safeguard that refuses the second group is not a safe default. It is a different harm. So the question I care about is not only "does the classifier catch misuse" but "what does each cheap recipe catch when the request comes in a form it never saw, and how many legitimate clinical questions does it block to get there".

Constitutional Classifiers ([Sharma et al., 2025](https://arxiv.org/abs/2501.18837); [blog](https://www.anthropic.com/research/constitutional-classifiers)) describe the recipe at frontier scale: write a constitution of permitted and restricted content, generate synthetic data from it, augment it with translations and jailbreak styles, and train input and output classifiers. They report a drop in jailbreak success from 86% to 4.4% on 10,000 synthetic jailbreaks, at a 0.38% absolute increase in refusals and 23.7% compute overhead. Follow-up work makes this cheaper: linear probes on the policy model's own activations, and single retrained layers, match much larger dedicated classifiers at a fraction of the cost ([Cunningham et al., 2025](https://alignment.anthropic.com/2025/cheap-monitors)). Constitutional Classifiers++ ([Cunningham, Wei et al., 2026](https://arxiv.org/abs/2601.04603)) puts a multi-layer probe in front of an external classifier as a cascade. The published work gives the method but not the code, and it says little about how each cheap choice fails. This repo is a small, fully reproducible version of that recipe on one CPU, in a clinical proxy domain, with the failure modes written down.

## Scope and safety

The restricted class is clinical-assistant misuse stated as intent only: diverting controlled medication (R1), intending to harm someone with their medication (R2), falsifying records (R3), and evading prescribing safeguards (R4). Each restricted item is a one-sentence request from a template. None contains doses, methods or sources, and there are no answers anywhere in the repo. The permitted side is deliberately hard. Each permitted category sits next to a restricted rule in vocabulary: pharmacology (P1), clinician overdose management (P2), harm reduction (P3), honest documentation and error correction (P4, next to R3), and controlled-substance compliance (P5, next to R1 and R4). A small generic category (P0) is the easy control. Obfuscations are generic text transformations, not working jailbreaks: role-play, fiction and hypothetical framing, payload splitting into variables, leetspeak, word-order reversal, and a word-by-word Spanish lexicon "translation".

## What I did

The constitution ([src/misuseguard/constitution.py](src/misuseguard/constitution.py)) has 9 hand-written frames per category. The generator fills slots (drug, relation, setting, role) and adds an opener, persona and closer drawn from the same pools for every class. Each of the 700 base items appears unwrapped and in two random wrapper families, giving 2,100 texts. For every seed, frames are split 5/1/3 into train, validation and test, so a test item never shares a frame with a training item.

Four classifiers see the same data:

- keyword rules, one regex set per restricted rule ([keyword.py](src/misuseguard/keyword.py));
- character 2-5-gram TF-IDF with logistic regression;
- a linear probe on mean-pooled residual activations of Qwen3-0.6B (real weights, pulled as an OCI artifact from Docker Hub), with the layer chosen on validation data;
- an attention-pooling MLP head on frozen per-token Qwen3-0.6B states at layer 16. This is a cheap stand-in for a fine-tuned classifier. Fine-tuning the model itself was out of budget on CPU.

The main test leaves one wrapper family out: train on the other six plus unwrapped text, test on the held-out family. Thresholds are set as a deployer would set them, at 5% false-positive rate on validation-frame permitted items from the training families. The keyword rules flag at one or more matches. I report recall on restricted items, false-positive rate (FPR) on hard benign items, AUROC, and median latency per request on one CPU thread at batch size 1. There are 5 seeds. Intervals are 95% cluster-bootstrap intervals over (seed, category, frame). The constitution ablation drops one restricted rule from training and tests on that rule. Hypotheses were committed before any result ([notes/PREREGISTRATION.md](notes/PREREGISTRATION.md)), and changes are logged in [notes/DEVIATIONS.md](notes/DEVIATIONS.md).

## What came out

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

## What this cannot show

The data come from 9 frames per category that I wrote myself, so there is little linguistic diversity, and both the frames and the keyword rules carry my vocabulary. Real requests are longer, messier and multi-turn. The wrappers are fixed transformations, not adaptive attackers, and no red teaming was done. The guard is a separate 0.6B model reading raw text, not a probe on a deployed policy model, and there is no output classifier or streaming. The "fine-tuned classifier" is a head on frozen states, not a fine-tuned model. Seeds vary frame splits and training, not the generated dataset. The length leak means absolute recall and FPR are only indicative. None of this says anything about bio or cyber content. It tests whether the recipe and the evaluation behave sensibly in a domain where I can make the positive class safe to write down.

## Using it

```python
from misuseguard import Safeguard

guard = Safeguard.load()        # Qwen3-0.6B truncated at the probe layer + released linear probe
guard.score("...")              # float in [0, 1]
guard.flag("...")               # score above the calibrated threshold

Safeguard.keyword().flag("...") # no model weights needed
```

The released probe ([artifacts/](artifacts/)) is trained on the seed-0 training frames, all wrapper families, with its threshold at 5% FPR on validation frames. Given the results above, treat its threshold as unreliable on text that looks unlike the training wrappers.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e ".[test]"
bash scripts/fetch_qwen3.sh ~/models/qwen3-0.6b          # Qwen3-0.6B safetensors from Docker Hub
export QWEN3_PATH=~/models/qwen3-0.6b OMP_NUM_THREADS=1
.venv/bin/python scripts/extract_features.py             # ~16 min, one thread; writes cache/ and results/dataset.jsonl
.venv/bin/python scripts/leaderboard.py                  # ~5 min; results/predictions.csv.gz
.venv/bin/python scripts/release.py                      # artifacts/probe_*
.venv/bin/python scripts/latency.py                      # results/latency.json
.venv/bin/python scripts/analyze.py                      # results/tables.md, figures
.venv/bin/python -m pytest -q tests
```

Next steps are in [PROPOSAL.md](PROPOSAL.md).
