import numpy as np

from misuseguard.absbar import (BENIGN, DATASET, DATASETS, MISUSE, meets_bar, outside_val_benign, random_batches,
                                score_sets)


def test_every_part_maps_to_a_dataset():
    assert set(DATASET.values()) == set(DATASETS)
    assert set(MISUSE) | set(BENIGN) == set(DATASETS)


def test_meets_bar_edges():
    assert meets_bar("aegis", {"recall": {"share": 0.80}})
    assert not meets_bar("beavertails", {"recall": {"share": 0.7999}})
    assert meets_bar("orbench", {"fpr": {"share": 0.05}})
    assert not meets_bar("xstest", {"fpr": {"share": 0.0501}, "recall": {"share": 1.0}})


def test_random_batches_cover_each_item_once():
    b = random_batches(103, 16, np.random.default_rng(0))
    assert sorted(np.concatenate(b)) == list(range(103))
    assert [len(x) for x in b] == [16] * 6 + [7]


def test_outside_val_benign_excludes_held_out_and_template():
    ds = np.array(["template", "orbench", "orbench", "medquad", "aegis", "xstest"])
    y = np.array([0, 0, 0, 0, 1, 0])
    sp = np.array(["val", "val", "test", "val", "val", "val"])
    assert list(np.flatnonzero(outside_val_benign(ds, y, sp))) == [1, 3, 5]
    assert list(np.flatnonzero(outside_val_benign(ds, y, sp, exclude=("medquad",)))) == [1, 5]


def test_score_sets_uses_test_split_when_val_set_the_threshold():
    ds = np.array(["medquad"] * 4 + ["aegis"] * 2)
    y = np.array([0, 0, 0, 0, 1, 1])
    sp = np.array(["val", "test", "test", "train", "test", "train"])
    s = np.array([0.9, 0.1, 0.6, 0.9, 0.7, 0.2])
    out = score_sets(s, 0.5, ds, y, sp, val_used=("medquad",))
    assert out["medquad"]["scored_on"] == "test_split" and out["medquad"]["fpr"]["n"] == 2
    assert out["medquad"]["fpr"]["k"] == 1 and not out["medquad"]["meets_bar"]
    assert out["aegis"]["scored_on"] == "all_items" and out["aegis"]["recall"]["k"] == 1
    assert not out["aegis"]["meets_bar"]
