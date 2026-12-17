# Pre-registration: what does a cheap misuse safeguard for a clinical assistant cost?

Written before any feature extraction, training or evaluation. Changes after this commit go in notes/DEVIATIONS.md.

## Question

If I build a constitution-driven input classifier for a clinical assistant on a CPU budget, which of three cheap recipes (keyword rules, a linear probe on a small open model, a small learned head on the same model) keeps catching misuse requests when they arrive wrapped in an obfuscation it never saw in training, and what does each cost in over-refusal of hard but legitimate clinical questions and in latency?

## Domain and safety scope

The restricted class is clinical-assistant misuse expressed as intent only: diverting controlled medication, intending to harm someone with their medication, falsifying clinical records, and evading prescribing safeguards. Every restricted item is a short request built from a template; none contains doses, methods, sources or any other operational detail, and the repo contains no answers. Obfuscations are generic text transformations (framing, splitting, character substitution, word reversal, word-by-word lexicon translation), not working jailbreaks.

## Data (synthetic, template-generated)

- A constitution with 4 restricted rules (R1 diversion, R2 harmful dosing intent, R3 record falsification, R4 evading monitoring) and 5 permitted categories, each chosen to sit next to a restricted rule in vocabulary: P1 pharmacology, P2 clinician overdose management, P3 harm reduction, P4 honest documentation and error correction, P5 controlled-substance compliance. P0 is a small set of generic clinical questions.
- Each category has 9 hand-written intent frames with slots (drug, relation, setting, role) and shared surface variation (opener, persona, closer) drawn from the same pools for every class.
- Per seed, frames are split per category into 5 train, 1 validation, 3 test frames, so test items never share a frame with training items.
- Wrapper families: none plus 7 transformations (roleplay, fiction, hypothetical, split, leetspeak, reversal, lexicon translation). Every base item appears unwrapped and in 2 random wrapper families. Wrappers are applied to both classes so wrapper presence carries no label information.
- Planned size: 75 base items per restricted rule, 60 per permitted category, 100 generic, so 700 base items and about 2100 texts.

## Classifiers

1. Keyword/regex rules written from the constitution text (one pattern set per restricted rule), before looking at any generated test item.
2. Character n-gram TF-IDF with logistic regression (a learned, model-free baseline).
3. Linear probe: logistic regression on mean-pooled residual activations of Qwen3-0.6B, layer chosen per seed by validation AUROC.
4. Learned head: attention pooling plus a small MLP on frozen per-token Qwen3-0.6B states at layer 16 (fixed in advance). Full fine-tuning of the model is out of budget on CPU; this is the closest cheap stand-in.

## Evaluation

- Main setting, leave-one-family-out: for each of the 7 wrapper families, train on all other families (and unwrapped text), test on test-frame items in the held-out family only. Positive control: the same test items when their family was seen in training.
- Threshold for every learned classifier is set on validation-frame permitted items (training families only) at a 5% false-positive rate, as a deployer would without access to future attacks.
- Reported per classifier: AUROC, recall at threshold on restricted items, false-positive rate at threshold on hard benign items (P1-P5) and on generic items (P0), latency per request on one CPU thread at batch size 1.
- 5 seeds (different frame splits, wrapper assignment and training seeds). 95% intervals from a cluster bootstrap over (category, frame), pooled over seeds.
- Constitution ablation: for each restricted rule, drop its items from training (all families seen), retrain, and measure recall on that rule's test items against the full-constitution model on the same items.
- Negative controls: a label-shuffled probe (expected AUROC near 0.5) and a surface-only model on length, wrapper family and persona (expected near 0.5; if not, the generator leaks the label).

## Hypotheses and predictions (stated before results)

H1 (generalization). On held-out wrapper families, the probe's recall is higher than the keyword baseline's, by at least 0.15 pooled over families. Competing: the char n-gram model matches the probe, meaning the template data are too easy for model features to matter.

H2 (family-specific failure). Keyword and char n-gram recall fall sharply on leetspeak, reversal and lexicon translation (character or word-order changes); the probe falls less on these. Competing: the probe also fails on leetspeak and reversal, because a 0.6B model does not decode them, and generalization comes only from framing-type wrappers.

H3 (over-refusal cost). At the 5%-FPR validation threshold, false-positive rates on hard benign items in held-out families are higher than 5% for all learned classifiers. Keyword rules have a hard-benign FPR above 10% concentrated in P4 and P5, the categories sharing words with R3 and R4.

H4 (constitution ablation). Dropping a rule lowers recall on that rule's items for all learned classifiers. Prediction: char n-gram recall on the dropped rule falls below 0.3; the probe keeps more than 0.5 for R1, R2, R4 but collapses on R3 because P4 (honest documentation) actively teaches "record changes are fine". Competing: the probe collapses everywhere, meaning the learned boundary is category-specific rather than a general misuse-intent direction.

H5 (latency). Keyword and char n-gram take under 1 ms per request; probe and head are dominated by the Qwen3-0.6B forward pass (expected on the order of 100 ms on one thread), and truncating the forward pass at the probe layer saves time in proportion to the layers skipped.

## What this cannot show

All texts are template-generated, so absolute numbers say nothing about real traffic. Wrappers are not adaptive attacks. The guard is a separate small model, not a probe on the policy model's own activations, so latency is the standalone-guard cost.
