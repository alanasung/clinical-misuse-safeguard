"""Helpers for the more-seeds test (notes/PREREGISTRATION_MORE_SEEDS.md)."""
import numpy as np

from .stable import ensemble_logodds


def seed_draw(seeds, rng) -> tuple:
    """Draw len(seeds) seeds with replacement, returned sorted so equal multisets share a cache key."""
    seeds = list(seeds)
    return tuple(sorted(seeds[i] for i in rng.integers(0, len(seeds), len(seeds))))


class Ensembles:
    """Mean-probability ensembles of one arm's seeds and their thresholds, cached by seed multiset."""

    def __init__(self, members: dict, thr_fn):
        self.members, self.thr_fn, self.cache = members, thr_fn, {}

    def get(self, draw: tuple):
        if draw not in self.cache:
            s = ensemble_logodds([self.members[k] for k in draw])
            self.cache[draw] = (s, self.thr_fn(s))
        return self.cache[draw]


def percentile_ci(vals) -> list:
    v = np.asarray(vals, dtype=float)
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def reading(ci, committed: bool) -> str:
    """Compare a 'below zero' decision from a new interval with the committed one."""
    now = bool(ci[1] < 0)
    if now == committed:
        return "keeps"
    return "no longer shown" if committed else "reversed"
