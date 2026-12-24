import numpy as np

from misuseguard.lodo import (DATASET, DATASETS, assign_splits, bucket_batches, evaluate, fold_check, opposite_pool,
                              split_part)


def test_split_part_sizes_and_seed():
    s = split_part(55)
    assert (s == "train").sum() == 33 and (s == "val").sum() == 11 and (s == "test").sum() == 11
    assert (split_part(55) == s).all()


def test_assign_splits_per_part():
    sets = np.array(["a"] * 10 + ["b"] * 5 + ["a"] * 10)
    s = assign_splits(sets)
    assert (s[sets == "a"] == split_part(20)).all()
    assert (s[sets == "b"] == split_part(5)).all()


def test_every_part_maps_to_a_dataset():
    assert set(DATASET.values()) == set(DATASETS)


def test_bucket_batches_cover_each_item_once():
    lens = np.random.default_rng(1).integers(1, 100, 1000)
    b = bucket_batches(lens, 16, np.random.default_rng(0), chunk=200)
    flat = np.concatenate(b)
    assert sorted(flat) == list(range(1000))
    assert max(len(x) for x in b) == 16
    assert all(np.all(np.diff(lens[x]) >= 0) for x in b)


def _toy():
    ds = np.array(["beavertails"] * 4 + ["medquad"] * 4 + ["xstest"] * 4)
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1])
    sp = np.array(["test", "train", "test", "train", "test", "test", "train", "test", "test", "test", "test", "train"])
    s = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.6, 0.3, 0.2, 0.4, 0.1, 0.5, 0.95])
    return ds, y, sp, s


def test_opposite_pool_uses_other_test_splits():
    ds, y, sp, _ = _toy()
    pool = opposite_pool("medquad", 0, ds, y, sp)
    assert list(np.flatnonzero(pool)) == [0, 2, 10]


def test_evaluate_benign_only_and_xstest():
    ds, y, sp, s = _toy()
    m = evaluate("medquad", np.ones(len(ds), bool), s, 0.5, ds, y, sp)
    assert "recall" not in m and m["fpr"]["k"] == 1 and m["fpr"]["n"] == 4
    # medquad (0.1, 0.6, 0.3, 0.2) against harmful test items of other sets (0.9, 0.2, 0.5): 8.5 of 12 pairs
    assert m["auroc"] == round(8.5 / 12, 3)
    x = evaluate("xstest", sp == "test", s, 0.45, ds, y, sp)
    assert x["recall"]["n"] == 1 and x["fpr"]["n"] == 2 and x["auroc"] == 1.0


def test_fold_check():
    tpl = {"recall": {"share": 0.6}, "fpr": {"share": 0.1}}
    assert fold_check("beavertails", {"recall": {"share": 0.5}}, tpl)
    assert not fold_check("beavertails", {"recall": {"share": 0.49}}, tpl)
    assert fold_check("orbench", {"fpr": {"share": 0.2}}, tpl)
    assert not fold_check("orbench", {"fpr": {"share": 0.21}}, tpl)
