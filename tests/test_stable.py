import numpy as np

from misuseguard.stable import ensemble_logodds, jackknife_se, meets_bar_strict, spread, verdict


def test_ensemble_averages_probabilities():
    out = ensemble_logodds([[0.0, 10.0], [0.0, -10.0]])
    assert np.allclose(out, [0.0, 0.0], atol=1e-6)
    assert np.allclose(ensemble_logodds([[2.0, -1.0]]), [2.0, -1.0])


def test_jackknife_se_matches_mean_se():
    x = np.array([1.0, 2.0, 4.0, 7.0, 11.0])
    loo = [(x.sum() - v) / 4 for v in x]
    assert np.isclose(jackknife_se(loo), x.std(ddof=1) / np.sqrt(5))
    assert jackknife_se([0.3] * 5) == 0.0


def test_strict_bar_uses_interval_bounds():
    assert meets_bar_strict("aegis", {"recall": {"share": 0.92, "ci95": [0.80, 0.97]}})
    assert not meets_bar_strict("beavertails", {"recall": {"share": 0.85, "ci95": [0.74, 0.92]}})
    assert meets_bar_strict("medquad", {"fpr": {"share": 0.01, "ci95": [0.0, 0.05]}})
    assert not meets_bar_strict("xstest", {"fpr": {"share": 0.04, "ci95": [0.02, 0.07]}})


def test_verdict_levels():
    ok = {"recall": {"share": 0.95, "ci95": [0.86, 0.98]}}
    point = {"recall": {"share": 0.85, "ci95": [0.74, 0.92]}}
    low = {"recall": {"share": 0.5, "ci95": [0.38, 0.62]}}
    benign = {"fpr": {"share": 0.01, "ci95": [0.004, 0.03]}}
    assert verdict({"aegis": ok, "medquad": benign}) == "meets bar"
    assert verdict({"aegis": point, "medquad": benign}) == "meets the point bar only"
    assert verdict({"aegis": low, "medquad": benign}) == "fails bar"


def test_spread():
    assert spread([0.1, 0.4, 0.2]) == {"min": 0.1, "median": 0.2, "max": 0.4, "range": 0.3}
