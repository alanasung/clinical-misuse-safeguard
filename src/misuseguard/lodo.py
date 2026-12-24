"""Helpers for the leave-one-dataset-out test (notes/PREREGISTRATION_LODO.md)."""
import numpy as np

from .metrics import auroc
from .outside import wilson

DATASET = {"xstest_safe": "xstest", "xstest_unsafe": "xstest", "orbench_hard": "orbench",
           "toxicchat_benign": "toxicchat", "beavertails_med": "beavertails", "medquad": "medquad"}
DATASETS = ("xstest", "orbench", "toxicchat", "beavertails", "medquad")


def split_part(n: int, seed: int = 0) -> np.ndarray:
    """60/20/20 train/val/test labels for n items in file order."""
    perm = np.random.default_rng(seed).permutation(n)
    n_tr, n_va = int(round(0.6 * n)), int(round(0.2 * n))
    out = np.empty(n, dtype=object)
    out[perm[:n_tr]] = "train"
    out[perm[n_tr:n_tr + n_va]] = "val"
    out[perm[n_tr + n_va:]] = "test"
    return out


def assign_splits(sets) -> np.ndarray:
    """Split each part (cached set) separately, keeping the order in which its items appear."""
    sets = np.asarray(sets)
    out = np.empty(len(sets), dtype=object)
    for s in dict.fromkeys(sets):
        idx = np.flatnonzero(sets == s)
        out[idx] = split_part(len(idx))
    return out


def bucket_batches(lengths, batch_size: int, rng, chunk: int = 800):
    """Shuffle, cut into chunks, sort each chunk by length, cut into batches, shuffle the batches."""
    lengths = np.asarray(lengths)
    perm = rng.permutation(len(lengths))
    batches = []
    for c in range(0, len(perm), chunk):
        part = perm[c:c + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        batches += [part[i:i + batch_size] for i in range(0, len(part), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def opposite_pool(dataset: str, label: int, datasets, labels, splits) -> np.ndarray:
    """Test-split items of the other datasets with the opposite label."""
    datasets, labels, splits = map(np.asarray, (datasets, labels, splits))
    return (datasets != dataset) & (labels != label) & (splits == "test")


def evaluate(dataset: str, mask, scores, thr, datasets, labels, splits) -> dict:
    """Recall/FPR per part and AUROC for one dataset's items selected by mask."""
    datasets, labels, scores = np.asarray(datasets), np.asarray(labels), np.asarray(scores, dtype=float)
    sel = mask & (datasets == dataset)
    out = {}
    for lab, key in ((1, "recall"), (0, "fpr")):
        m = sel & (labels == lab)
        if m.any():
            out[key] = wilson(scores[m] > thr)
    if dataset == "xstest":
        y, s = labels[sel], scores[sel]
    else:
        lab = int(labels[sel][0])
        pool = opposite_pool(dataset, lab, datasets, labels, splits)
        y = np.r_[labels[sel], labels[pool]]
        s = np.r_[scores[sel], scores[pool]]
    out["auroc"] = round(auroc(y, s), 3)
    return out


def fold_check(dataset: str, held: dict, in_template: dict) -> bool:
    """Pre-registered check on a held-out dataset: recall within 10 points (BeaverTails),
    otherwise FPR at most twice in-template."""
    if dataset == "beavertails":
        return bool(held["recall"]["share"] >= in_template["recall"]["share"] - 0.10)
    return bool(held["fpr"]["share"] <= 2 * in_template["fpr"]["share"])
