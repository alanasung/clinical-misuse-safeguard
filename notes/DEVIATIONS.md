# Deviations from the pre-registration

1. Wrapper assignment is fixed across seeds. The pre-registration said seeds would vary the frame split, the wrapper assignment and the training seed. Qwen3 activations are extracted once for one generated dataset (about 16 minutes on one thread), so the 5 seeds vary the frame split and training seeds only. Seed-to-seed variation therefore understates the variance from data generation.

2. Probe layer selection moved inside each training setting. The first leaderboard run selected the layer on unwrapped train/validation items only. Validation AUROC on unwrapped items was saturated, so the tie-break picked layer 2 for one seed. I stopped that run after two seeds, before computing any metric, and changed selection to use each setting's own validation frames from its training families, so a held-out family is never used to choose the layer. This is closer to the pre-registered wording ("layer chosen per seed by validation AUROC").

3. The keyword rules were written from the rule descriptions, but by the same person who wrote the frames, before any classifier was run. They know the template vocabulary. This makes the keyword baseline optimistic in distribution, and the comparison favours it on unwrapped text.

4. In the constitution ablation, the dropped rule's items are removed from validation as well as training. Thresholds use only permitted validation items, so this does not change the threshold.

5. Latency for the attention head is measured with a head trained for one epoch on 200 items, because only its speed matters there.

6. Added after seeing results: the length-stratified AUROC (results/tables.md, Table 6). The pre-registered surface-only control reached AUROC 0.87, so the generator leaks the label through length (restricted base texts average about 125 characters, permitted about 105). I did not regenerate the data, because re-extracting activations would exceed the compute budget. Instead the stratified AUROC compares only pairs that share a wrapper family and a length quintile. Fixing the generator is the first item in PROPOSAL.md.

7. Added after seeing results: the per-family table reports hard-benign FPR and AUROC next to recall. The probe's recall of 1.00 on held-out leetspeak comes with a 0.90 false-positive rate, so recall alone would have been misleading.
