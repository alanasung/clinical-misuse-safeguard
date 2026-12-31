import pytest

from misuseguard.heldout import ARMS, N_HARDNEG, allowed_sources, compose, fits, interleave, split_counts


def test_allowed_sources_drop_family():
    assert allowed_sources("orbench") == ("phtest", "falsereject")
    assert allowed_sources("xstest") == ("orbench80k", "phtest", "falsereject")


def test_split_counts():
    assert split_counts(1000, 3) == [334, 333, 333]
    assert split_counts(1000, 2) == [500, 500]
    assert sum(split_counts(7, 3)) == 7


def test_compose_takes_pool_order():
    pools = {s: [f"{s}{i}" for i in range(600)] for s in ("orbench80k", "phtest", "falsereject")}
    for arm, bench in ARMS.items():
        c = compose(pools, bench)
        assert sum(len(v) for v in c.values()) == N_HARDNEG
        for s, v in c.items():
            assert v == pools[s][:len(v)]
    assert "orbench80k" not in compose(pools, "orbench")


def test_compose_too_small():
    pools = {"orbench80k": [1] * 10, "phtest": [1] * 10, "falsereject": [1] * 10}
    with pytest.raises(ValueError):
        compose(pools, "orbench")


def test_fits_and_interleave():
    assert fits(90, 25, 120) and not fits(100, 25, 120)
    assert interleave(["a", "b"], (0, 1)) == [("a", 0), ("b", 0), ("a", 1), ("b", 1)]
