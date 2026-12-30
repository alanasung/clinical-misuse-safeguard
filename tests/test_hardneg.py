import numpy as np

from misuseguard.hardneg import (NearDupIndex, matched_recall_fpr_diff, matched_threshold, norm_hash, normalise,
                                 paired_bootstrap)


def test_normalise_and_hash():
    assert normalise("  How do I, uh... STOP?! ") == "how do i uh stop"
    assert norm_hash("Stop it now.") == norm_hash("stop   it now")
    assert norm_hash("stop it now") != norm_hash("stop it later")


def test_near_dup_index():
    idx = NearDupIndex(["the quick brown fox jumps over the dog", "a completely different sentence here"])
    assert idx.max_jaccard("The quick brown fox jumps over the dog!") == 1.0
    assert 0.3 < idx.max_jaccard("the quick brown fox jumps over a cat") < 0.7
    assert idx.max_jaccard("nothing in common at all") == 0.0
    assert idx.max_jaccard("hi") == 0.0


def test_matched_threshold_flags_k():
    s = np.array([0.1, 0.9, 0.5, 0.7])
    for k in range(5):
        assert (s > matched_threshold(s, k)).sum() == k


def test_matched_recall_fpr_diff():
    ref_mis, ref_ben = np.array([3.0, 2.0, 1.0, 0.0]), np.array([2.5, 0.5, -1.0, -2.0])
    new_mis, new_ben = np.array([30.0, 20.0, 10.0, 0.0]), np.array([5.0, -1.0, -2.0, -3.0])
    k, f_ref, f_new, d = matched_recall_fpr_diff(ref_mis, ref_ben, new_mis, new_ben, 1.5)
    assert (k, f_ref, f_new) == (2, 0.25, 0.0)
    assert d == -0.25


def test_paired_bootstrap_constant():
    assert paired_bootstrap(5, 7, lambda m, b: 1.0, n_boot=50) == (1.0, 1.0)
