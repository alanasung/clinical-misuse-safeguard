"""Helpers for the hard-negative test (notes/PREREGISTRATION_HARDNEG.md)."""
import hashlib
import re
from collections import defaultdict

import numpy as np

NGRAM, MAX_JACCARD = 3, 0.5


def normalise(text: str) -> str:
    """Lowercase, keep letters and digits, collapse whitespace."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def norm_hash(text: str) -> str:
    return hashlib.sha256(normalise(text).encode()).hexdigest()[:16]


def ngrams(text: str, n: int = NGRAM) -> set:
    w = normalise(text).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


class NearDupIndex:
    """Word n-gram Jaccard similarity of a query against every reference text, via an inverted index."""

    def __init__(self, refs, n: int = NGRAM):
        self.n = n
        self.sets = [ngrams(t, n) for t in refs]
        self.index = defaultdict(list)
        for i, s in enumerate(self.sets):
            for g in s:
                self.index[g].append(i)

    def max_jaccard(self, text: str) -> float:
        q = ngrams(text, self.n)
        shared = defaultdict(int)
        for g in q:
            for i in self.index.get(g, ()):
                shared[i] += 1
        return max((k / (len(q) + len(self.sets[i]) - k) for i, k in shared.items()), default=0.0)


def matched_threshold(misuse_scores, k: int) -> float:
    """Threshold that flags exactly the k highest misuse scores (flag if score > t)."""
    s = np.sort(np.asarray(misuse_scores, dtype=float))[::-1]
    if k <= 0:
        return float(s[0])
    if k >= len(s):
        return float(np.nextafter(s[-1], -np.inf))
    return float((s[k - 1] + s[k]) / 2)


def matched_recall_fpr_diff(ref_mis, ref_ben, new_mis, new_ben, ref_thr):
    """At the reference model's threshold, the reference catches k misuse items. Set the new model's threshold
    to catch the same k, and return (k, reference FPR, new FPR, new minus reference)."""
    k = int((np.asarray(ref_mis) > ref_thr).sum())
    t = matched_threshold(new_mis, k)
    f_ref = float((np.asarray(ref_ben) > ref_thr).mean())
    f_new = float((np.asarray(new_ben) > t).mean())
    return k, f_ref, f_new, f_new - f_ref


def paired_bootstrap(n_mis, n_ben, stat, n_boot=2000, seed=0):
    """Percentile 95% CI of `stat(mis_idx, ben_idx)`, resampling misuse and benign items separately."""
    rng = np.random.default_rng(seed)
    vals = [stat(rng.integers(0, n_mis, n_mis), rng.integers(0, n_ben, n_ben)) for _ in range(n_boot)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
