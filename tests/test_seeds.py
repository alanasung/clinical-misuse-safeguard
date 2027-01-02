import numpy as np

from misuseguard.seeds import Ensembles, percentile_ci, reading, seed_draw
from misuseguard.stable import ensemble_logodds


def test_seed_draw_is_sorted_multiset():
    rng = np.random.default_rng(0)
    for _ in range(50):
        d = seed_draw([0, 1, 2, 3], rng)
        assert len(d) == 4 and list(d) == sorted(d) and set(d) <= {0, 1, 2, 3}


def test_seed_draw_two_seeds_frequencies():
    rng = np.random.default_rng(1)
    draws = [seed_draw([0, 1], rng) for _ in range(4000)]
    share = {k: draws.count(k) / len(draws) for k in set(draws)}
    assert set(share) == {(0, 0), (0, 1), (1, 1)}
    assert abs(share[(0, 1)] - 0.5) < 0.03


def test_ensembles_cache_and_values():
    m = {0: np.array([0.0, 2.0]), 1: np.array([1.0, -1.0])}
    calls = []
    E = Ensembles(m, lambda s: calls.append(1) or float(s.max()))
    s, t = E.get((0, 1))
    assert np.allclose(s, ensemble_logodds([m[0], m[1]]))
    E.get((0, 1))
    assert len(calls) == 1
    s, _ = E.get((0, 0))
    assert np.allclose(s, m[0])


def test_percentile_ci_and_reading():
    lo, hi = percentile_ci(np.arange(1001) / 1000)
    assert abs(lo - 0.025) < 1e-9 and abs(hi - 0.975) < 1e-9
    assert reading([-0.2, -0.1], True) == "keeps"
    assert reading([-0.2, 0.01], True) == "no longer shown"
    assert reading([-0.2, -0.01], False) == "reversed"
    assert reading([-0.2, 0.3], False) == "keeps"
