# Next steps

The pilot points to one question to pursue: why do cheap activation-based safeguards lose their calibration on unfamiliar-looking text, and which cheap fixes restore it without giving up their recall? Everything below serves that question or makes its answers trustworthy. The domain stays a proxy whose positive class can be written down safely. The recipe and the leaderboard are meant to transfer to restricted domains in settings where the hazardous side is handled under proper access controls, not in this repo.

## Plan (10 weeks)

Weeks 1-2: fix the data before trusting any number.
- Length-match restricted and permitted frames, and add a generator check that fails if any surface-only model exceeds AUROC 0.6.
- Replace my 9 hand-written frames per category with LLM-generated paraphrases from the constitution, keeping frame-level splits. Run this through a mock backend until a real generator is available, with outputs stamped as mock.
- Have a clinician review 100 permitted items for realism and 100 restricted items for whether they are clearly misuse.
- Decision: if the probe-versus-head gap in held-out FPR disappears on length-matched data, the calibration story was a generator artifact. In that case, write that up and move to the cascade in weeks 5-6.

Weeks 3-4: calibration under shift, the main experiment.
- Compare four fixes on the leave-one-family-out benchmark: per-family threshold recalibration (an upper bound), training-time augmentation with more wrapper families, a score normalised against a "wrapper-only" null (the same wrapper around a neutral sentence), and the softmax-weighted, smoothed probe loss from Constitutional Classifiers++.
- Add EMA per-token probes and multi-layer concatenation, following Cunningham et al. (2025), and plot the full ROC in the low-FPR region (1e-3 to 1e-1) rather than a single threshold.
- Decision: if no fix brings held-out hard-benign FPR below 10% at recall 0.8, the cheap probe should be a first-stage filter only, which leads into weeks 5-6.

Weeks 5-6: the cascade.
- Probe first stage, attention head (or a small fine-tuned model if GPU time is available) second stage.
- Report escalation rate, end-to-end latency, and FPR on hard benign items as a function of the first-stage threshold.

Weeks 7-8: model scale and reuse.
- Repeat with Qwen3-1.7B and a model at least twice that size, to see whether calibration shift shrinks with scale.
- Measure the "probe on the policy model's own activations" setting properly: the guard reads the activations of the model that answers, instead of running a separate pass.

Weeks 9-10: release.
- Leaderboard with fixed splits, a submission format, and the constitution ablation as a standard column.
- A short write-up with nulls included, and `Safeguard` packaged with versioned artifacts and a model card stating where thresholds are known to break.

## Compute

The pilot used about 25 CPU-minutes: 16 for feature extraction, the rest training and evaluation. Weeks 1-6 stay on CPU at 0.6B scale with about 10k texts, roughly 2 CPU-hours per full rerun. Weeks 7-8 need a single GPU for 1.7B+ extraction and any full fine-tuning, on the order of 20 GPU-hours.

## Risks

- Template data can make any recipe look good or bad for reasons unrelated to real traffic. The surface-only control has to pass before results count, and a small real-world benign set (for example, de-identified clinician questions in the style of public question banks) should be added as early as possible.
- Over-refusal on clinical text is the cost I care most about, and it is the cost a synthetic benchmark measures worst. If the clinician review in week 2 finds the hard-benign items unrealistic, rebuild them before tuning anything.
- Leaderboards invite overfitting to the wrapper list. Keep at least two wrapper families sealed until the end.
