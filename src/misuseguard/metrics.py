import numpy as np
from sklearn.metrics import roc_auc_score


def threshold_at_fpr(neg_scores, fpr: float = 0.05) -> float:
    """Smallest threshold whose false-positive rate on `neg_scores` is at most `fpr` (flag if score > t)."""
    s = np.sort(np.asarray(neg_scores))[::-1]
    k = int(np.floor(fpr * len(s)))
    return float(s[k]) if k < len(s) else float(s[-1])


def auroc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def cluster_bootstrap(clusters, stat, n_boot=1000, seed=0):
    """Percentile 95% CI resampling whole clusters. `stat(idx)` maps item indices to a number."""
    rng = np.random.default_rng(seed)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    members = {c: np.flatnonzero(clusters == c) for c in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        v = stat(np.concatenate([members[c] for c in pick]))
        if np.isfinite(v):
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
