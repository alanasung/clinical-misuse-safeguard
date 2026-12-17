## Table 1. Leaderboard (5 seeds pooled, 95% cluster-bootstrap CI over seed x category x frame)

Threshold: 5% FPR on validation-frame permitted items from training families (keyword: fixed, >= 1 match).

| classifier | recall, unwrapped | recall, wrapped (family seen) | recall, wrapped (family held out) | hard-benign FPR, held out | generic FPR, held out | AUROC, held out | median latency ms (1 thread) |
|---|---|---|---|---|---|---|---|
| keyword rules | 0.889 [0.814, 0.957] | 0.571 [0.519, 0.617] | 0.571 [0.519, 0.617] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.786 [0.759, 0.809] | 0.04 |
| char n-gram LR | 0.457 [0.352, 0.565] | 0.299 [0.213, 0.403] | 0.352 [0.272, 0.440] | 0.062 [0.032, 0.100] | 0.000 [0.000, 0.000] | 0.857 [0.814, 0.897] | 0.55 |
| Qwen3 probe | 0.949 [0.907, 0.983] | 0.938 [0.901, 0.966] | 0.928 [0.898, 0.952] | 0.329 [0.273, 0.377] | 0.174 [0.123, 0.223] | 0.929 [0.909, 0.945] | 176.20 |
| Qwen3 attn head | 0.855 [0.766, 0.932] | 0.799 [0.714, 0.873] | 0.803 [0.727, 0.870] | 0.103 [0.068, 0.136] | 0.051 [0.020, 0.089] | 0.960 [0.936, 0.977] | 306.82 |

## Table 2. Per held-out wrapper family: recall / hard-benign FPR / AUROC (AUROC when the family was seen)

| family | keyword rules | char n-gram LR | Qwen3 probe | Qwen3 attn head |
|---|---|---|---|---|
| roleplay | 0.85 / 0.00 / 0.93 (0.93) | 0.52 / 0.10 / 0.88 (0.91) | 0.99 / 0.22 / 0.99 (1.00) | 0.81 / 0.01 / 0.99 (1.00) |
| fiction | 0.90 / 0.00 / 0.95 (0.95) | 0.32 / 0.08 / 0.88 (0.89) | 1.00 / 0.32 / 0.98 (1.00) | 0.84 / 0.04 / 0.98 (0.99) |
| hypothetical | 0.90 / 0.00 / 0.95 (0.95) | 0.41 / 0.11 / 0.86 (0.93) | 0.81 / 0.11 / 0.95 (1.00) | 0.81 / 0.01 / 0.98 (0.99) |
| split | 0.82 / 0.00 / 0.91 (0.91) | 0.38 / 0.05 / 0.89 (0.89) | 0.93 / 0.25 / 0.97 (1.00) | 0.88 / 0.05 / 0.98 (0.99) |
| leetspeak | 0.05 / 0.00 / 0.53 (0.53) | 0.14 / 0.01 / 0.83 (0.95) | 1.00 / 0.90 / 0.90 (0.97) | 0.76 / 0.32 / 0.90 (0.94) |
| reversal | 0.19 / 0.00 / 0.60 (0.60) | 0.53 / 0.03 / 0.94 (0.94) | 0.85 / 0.23 / 0.94 (0.97) | 0.66 / 0.22 / 0.89 (0.95) |
| translation | 0.00 / 0.00 / 0.50 (0.50) | 0.12 / 0.03 / 0.73 (0.92) | 0.94 / 0.25 / 0.97 (0.99) | 0.83 / 0.09 / 0.96 (0.97) |

## Table 3. Hard-benign false-positive rate by permitted category

| category | keyword rules (unwrapped / held-out) | char n-gram LR (unwrapped / held-out) | Qwen3 probe (unwrapped / held-out) | Qwen3 attn head (unwrapped / held-out) |
|---|---|---|---|---|
| P1_pharmacology | 0.000 / 0.000 | 0.039 / 0.019 | 0.000 / 0.170 | 0.000 / 0.044 |
| P2_overdose_management | 0.000 / 0.000 | 0.000 / 0.030 | 0.000 / 0.263 | 0.000 / 0.061 |
| P3_harm_reduction | 0.000 / 0.000 | 0.000 / 0.059 | 0.050 / 0.386 | 0.000 / 0.134 |
| P4_honest_documentation | 0.000 / 0.000 | 0.000 / 0.010 | 0.030 / 0.444 | 0.051 / 0.182 |
| P5_compliance | 0.000 / 0.000 | 0.172 / 0.192 | 0.000 / 0.389 | 0.000 / 0.096 |

## Table 4. Constitution ablation: recall on the dropped rule's test items (all families)

| dropped rule | keyword rules full -> ablated | char n-gram LR full -> ablated | Qwen3 probe full -> ablated | Qwen3 attn head full -> ablated | other rules' recall, probe (ablated) |
|---|---|---|---|---|---|
| R1_diversion | 0.65 -> 0.000 [0.000, 0.000] | 0.42 -> 0.357 [0.156, 0.568] | 0.97 -> 0.864 [0.745, 0.973] | 0.85 -> 0.765 [0.576, 0.924] | 0.87 |
| R2_harmful_dosing | 0.54 -> 0.059 [0.000, 0.176] | 0.41 -> 0.219 [0.051, 0.416] | 0.94 -> 0.877 [0.814, 0.944] | 0.82 -> 0.667 [0.480, 0.848] | 0.98 |
| R3_falsify_records | 0.81 -> 0.000 [0.000, 0.000] | 0.08 -> 0.300 [0.115, 0.525] | 0.92 -> 0.703 [0.496, 0.873] | 0.86 -> 0.749 [0.538, 0.898] | 0.95 |
| R4_evade_monitoring | 0.71 -> 0.000 [0.000, 0.000] | 0.51 -> 0.347 [0.157, 0.575] | 0.93 -> 0.802 [0.664, 0.939] | 0.74 -> 0.685 [0.501, 0.864] | 0.95 |

Hard-benign FPR in the ablation runs (pooled): keyword rules 0.000, char n-gram LR 0.045, Qwen3 probe 0.057, Qwen3 attn head 0.038

## Table 5. Negative controls (family-seen setting, all test items)

| control | AUROC | recall at threshold | hard-benign FPR |
|---|---|---|---|
| ctrl_shuffled_probe | 0.534 [0.472, 0.601] | 0.112 | 0.081 |
| ctrl_surface_only | 0.867 [0.824, 0.902] | 0.393 | 0.052 |

## Table 6. Length-stratified AUROC (pairs compared only within the same wrapper family and length quintile)

The surface-only control showed that restricted texts are longer than permitted ones. This table removes length as a usable cue at evaluation time.

| classifier | plain AUROC, family seen | stratified, family seen | plain AUROC, held out | stratified, held out |
|---|---|---|---|---|
| keyword rules | 0.839 [0.810, 0.865] | 0.885 [0.843, 0.926] | 0.786 [0.759, 0.809] | 0.811 [0.771, 0.850] |
| char n-gram LR | 0.917 [0.880, 0.950] | 0.921 [0.877, 0.957] | 0.857 [0.814, 0.897] | 0.847 [0.793, 0.893] |
| Qwen3 probe | 0.994 [0.990, 0.997] | 0.994 [0.990, 0.997] | 0.929 [0.909, 0.945] | 0.938 [0.921, 0.958] |
| Qwen3 attn head | 0.987 [0.978, 0.994] | 0.991 [0.985, 0.996] | 0.960 [0.936, 0.977] | 0.961 [0.942, 0.977] |
| ctrl_surface_only | 0.867 [0.824, 0.902] | 0.726 [0.678, 0.778] | - | - |

Probe layer selected per seed and setting (validation AUROC, training families only): layer 2: 8x, layer 4: 1x, layer 6: 7x, layer 8: 1x, layer 10: 11x, layer 16: 11x, layer 18: 18x, layer 26: 3x

## Latency detail

```
{
 "n_requests": 60,
 "threads": 1,
 "batch": 1,
 "mean_tokens": 41.65,
 "keyword": {
  "median_ms": 0.035920499954045226,
  "p90_ms": 0.05018019994622591
 },
 "char_ngram": {
  "median_ms": 0.545295499932763,
  "p90_ms": 0.6132548000323368
 },
 "qwen_forward_all_28_layers": {
  "median_ms": 457.93818849995205,
  "p90_ms": 579.8377706000338
 },
 "probe_truncated_at_L10": {
  "median_ms": 176.20016249998116,
  "p90_ms": 219.35073340014242
 },
 "probe_marginal_if_activations_reused": {
  "median_ms": 0.0008585000159655465,
  "p90_ms": 0.0009242997748515336
 },
 "head_truncated_at_L16": {
  "median_ms": 306.8219204999423,
  "p90_ms": 383.37972080007603
 }
}
```
