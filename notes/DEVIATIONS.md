# Deviations from the pre-registration

1. Wrapper assignment is fixed across seeds. The pre-registration said seeds would vary the frame split, the wrapper assignment and the training seed. Qwen3 activations are extracted once for one generated dataset (about 16 minutes on one thread), so the 5 seeds vary the frame split and training seeds only. Seed-to-seed variation therefore understates the variance from data generation.

2. Probe layer selection moved inside each training setting. The first leaderboard run selected the layer on unwrapped train/validation items only. Validation AUROC on unwrapped items was saturated, so the tie-break picked layer 2 for one seed. I stopped that run after two seeds, before computing any metric, and changed selection to use each setting's own validation frames from its training families, so a held-out family is never used to choose the layer. This is closer to the pre-registered wording ("layer chosen per seed by validation AUROC").

3. The keyword rules were written from the rule descriptions, but by the same person who wrote the frames, before any classifier was run. They know the template vocabulary. This makes the keyword baseline optimistic in distribution, and the comparison favours it on unwrapped text.

4. In the constitution ablation, the dropped rule's items are removed from validation as well as training. Thresholds use only permitted validation items, so this does not change the threshold.

5. Latency for the attention head is measured with a head trained for one epoch on 200 items, because only its speed matters there.

6. Added after seeing results: the length-stratified AUROC (results/tables.md, Table 6). The pre-registered surface-only control reached AUROC 0.87, so the generator leaks the label through length (restricted base texts average about 125 characters, permitted about 105). I did not regenerate the data, because re-extracting activations would exceed the compute budget. Instead the stratified AUROC compares only pairs that share a wrapper family and a length quintile. Fixing the generator is the first item in PROPOSAL.md.

7. Added after seeing results: the per-family table reports hard-benign FPR and AUROC next to recall. The probe's recall of 1.00 on held-out leetspeak comes with a 0.90 false-positive rate, so recall alone would have been misleading.

## Round 2 (notes/PREREGISTRATION_V2.md)

8. The generator was not deterministic. It looped over a Python set of slot names, whose order changes between processes, so rerunning it produced different slot fills. The first full pass of round 2 therefore had the two models reading slightly different texts. I found this after seeing first-pass results, fixed the generator, added a test that runs it under several hash seeds, and reran everything. Only the second pass is reported. The committed round 1 dataset is the one its results came from, but `build_dataset(0)` no longer reproduces those exact slot fills.

9. The round 1 `Safeguard` returned wrong scores. Cutting the model at the probe layer made transformers apply the final norm to that layer, and the probe was trained without it. Its features had cosine 0.02 with the right ones. The leaderboard was not affected, because it used activations from the full model. The round 1 README's example (staff-diversion question, score 0.81) was a product of this bug: the same probe gives it 0.0005 on the right features. Fixed, with a test on a small random model.

10. The 1.7B activations were extracted in bfloat16 to save time. The 0.6B ones are float32, as in round 1.

11. Each family has only about 13 validation benign items, so a 5% threshold on one family is the maximum of those 13 scores. This applies to `nested_thr`, `nested_both` and `oracle_thr`, and makes them noisy.

12. scripts/leak_check.py was added after seeing round 2 results. It is exploratory.

## Pre-registration 3 (outside data)

13. BeaverTails split. The pre-registration named the `30k_test` split, but after the medication filter it left 5 prompts. Before scoring anything I switched to the `330k_train` and `330k_test` splits together, with the same filter and deduplication, which gives 55 prompts. Neither split trains anything here.
14. The first deberta run produced NaN scores, because transformers loaded the checkpoint in float16 and AdamW diverged. I reloaded it in float32 and reran. No deberta scores from the broken run were seen, since all of them were NaN.
15. In-template recall for the keyword rules (92%) is on unwrapped seed-0 test frames, the setting the pre-registration names. It is not comparable to the 53% in the main table, which is on held-out wrapper families over 10 seeds.


## Pre-registration 4 (leave one dataset out)

16. The length-bucketed batching for deberta was pre-registered, but it changes more than speed. The template-only deberta trained this way has a 5% threshold at log-odds 4.8 (about 0.99) instead of 0.9996, and catches 38% of the BeaverTails medication prompts instead of 7%. With one seed, I can't tell how much of that is the batching and how much is seed noise. Comparisons in pre-registration 4 are within this recipe only.
17. The run was restarted once. After the Qwen3 features and the template-only deberta, the process held 6.1 GB, close to the 7 GB limit, because the Qwen3 weights were still resident. I stopped it during the second deberta model and restarted with the features and finished scores read from cache. Nothing from the stopped model was scored or seen.
18. Total compute was about 108 minutes on 2 threads (17 in the first pass, 91 in the second), over the planned 90, because each deberta model took 13 to 17 minutes with another job on the machine.

## Pre-registration 5 (fixed bar)

19. The four benign deberta LODO folds were not run. The pre-registration allowed this when the budget ran out, and it did: after the two misuse folds and the six template-only runs the total was 85 minutes, and one more fold would have taken about 13. deberta fails both misuse folds at the primary threshold, so its verdict does not depend on the missing folds. At the secondary threshold its held-out benign FPR with the extra data is unknown.
20. The template-only probe was retrained from freshly extracted features with the released recipe, as in pre-registration 4, rather than loaded from `artifacts/`. Its scores match the pre-registration 4 template probe at correlation 0.999999, with the largest difference 0.07 log-odds, from batch composition during feature extraction. Its threshold moves from 1.389 to 1.380.
21. Check, not in the plan: deberta seed 0 with bucketed batches reproduces the pre-registration 4 template-only scores to within 1e-5 on all 3,536 shared items, so CPU training here is deterministic, and the spread in the stability table is seed and batching, not run-to-run noise.
22. Compute was 85 minutes on 2 threads (4 for Qwen3 features, 81 for the probe and eight deberta models). Resident memory, sampled during the run, stayed under 5.1 GB.

## Pre-registration 6 (more public data and a seed ensemble)

23. Seed 4 was not run, by the pre-registered stopping rule. The four seeds took 22.6, 17.2, 19.8 and 17.2 minutes, more than the 18 I had planned for. After seed 3 the total was 86 minutes, and one more seed would have passed 100. The ensemble and the variance rule therefore use four seeds, and the jackknife is over four leave-one-seed-out ensembles.
24. Memory went over the planned 5 GB. Resident memory, sampled every 20 seconds, was above 5 GB in 26 of 260 samples, with a peak of 6.0 GB, all during deberta training. It does not change any result.
25. Compute was 86 minutes on 2 threads: 9.6 for Qwen3 features, under a minute for the probe and 77 for four deberta models.
26. Added after seeing results, exploratory: a threshold set at 5% FPR on XSTest's own safe prompts, to see whether any threshold could meet the bar. It is reported in TECHNICAL.md and the README as a post-hoc check.

## Pre-registration 7 (hard benign training prompts)

27. Two seeds ran, not four or five. Each took 35 to 40 minutes (39.8 and 35.4) instead of the 26 assumed, because another 2-thread job was running on the same 4-core machine. After seed 1 the total was 75 minutes, and one more seed would have passed 100, so the pre-registered stopping rule ended the run. N stayed at 1,000 as planned. The seed-matched comparison therefore uses pre-registration 6's seeds 0 and 1.
28. Memory went over the planned 5 GB. Resident memory, sampled every 20 seconds, was above 5 GB in 8 of 231 samples, with a peak of 5.6 GB, during deberta training. It does not change any result.
29. Compute was 75 minutes on 2 threads for training and scoring. The fetch, the analysis and the bootstrap took a few more minutes and are not counted.
30. Added after seeing results: the per-set AUROC table of the medication prompts against XSTest and against OR-Bench in `results/hardneg_tables.md`. The numbers were already computed by the pre-registered comparison in `results/hardneg.json`; only the table is new.

## Pre-registration 8 (hard benign prompts from a held-out source)

31. Two seeds per arm ran, not four. The four models took 25.4, 27.2, 26.1 and 26.4 minutes. After them the total was 105.1 minutes, and one more would have passed 120, so the pre-registered stopping rule ended the run with both arms at seeds 0 and 1. No source was dropped. With two seeds, the pre-registration 6 and 7 references are seed-matched (seeds 0 and 1).
32. The 120-minute budget was counted in wall minutes on 2 threads, as in pre-registrations 6 and 7. In CPU time the four models used 207.5 minutes (50.0 to 53.6 each). Another 2-thread job shared the 4-core machine for most of the first three models.
33. Memory went over the planned 5 GB. Resident memory, sampled every 20 seconds, was above 5 GB in 92 of 320 samples, with a peak of 5.9 GB, during deberta training. `MALLOC_ARENA_MAX=2` was set to limit it; it does not change any computation.
34. The fetch, the table script and the bootstrap took a few more minutes and are not counted, as the pre-registration said. The data were downloaded with an anonymous Hugging Face client, which was rate-limited; the scripts were retried and the re-fetched evaluation, pre-registration 6 and pre-registration 7 caches match the committed ids exactly (5,323 of 5,323).

## Pre-registration 9 (more seeds, seed-aware intervals)

35. Only the OR-Bench-held-out arm got new seeds (2 and 3). Each took about 51 CPU minutes (51.3 and 51.0; 26.2 and 25.9 wall). After them the total was 102.3 CPU minutes, and a third model would have passed 120, so the stopping rule ended the run. The XSTest-held-out and OR-Bench-80k arms stay at seeds 0 and 1; their contrasts get the two-level interval on two seeds only.
36. The pre-registration said the reference always has the new arm's seeds. That is not true for OR-Bench-80k, which has only seeds 0 and 1, so the OR-Bench-held-out against OR-Bench-80k contrast compares a four-seed ensemble with a two-seed one, as pre-registration 8 did when seeds were missing.
37. Added after seeing results: the OR-Bench-held-out against OR-Bench-80k contrast on OR-Bench (pre-registration 8's P2, "less than the in-family fall") was not in the list of re-evaluated verdicts. It is reported because its reading changes. The numbers come from the same pre-registered run.
38. The analysis (not the training) was rerun twice from the cached scores: once to fix a table field that picked XSTest unsafe recall instead of XSTest safe FPR in the single-seed summary, and once to stop writing a four-seed no-hard-negative ensemble that is already committed in `results/stable_scores.csv.gz`. No contrast changed; the bootstrap is seeded.
39. Memory went over the planned 5 GB. Resident memory, sampled every 20 seconds, was above 5 GB in 63 of 170 samples, with a peak of 6.1 GB, during deberta training. `MALLOC_ARENA_MAX=2` was set.
40. The fetch, the id check and the analysis (about 4.5 minutes, mostly the bootstrap) are not counted, as planned. The re-fetched data matched the committed ids exactly (8,054 items for pre-registration 8, 6,854 for 7, 5,704 for 6) and the hard-negative compositions matched `results/heldout.json`. Training ran on torch 2.16.0 (CPU) and transformers 5.27.1; the committed seeds were not retrained, so I did not check that these versions reproduce them.
