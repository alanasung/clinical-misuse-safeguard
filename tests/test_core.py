import numpy as np

from misuseguard import Safeguard
from misuseguard.classifiers import CharNgram, HeadClassifier, LinearProbe
from misuseguard.keyword import KeywordGuard
from misuseguard.metrics import cluster_bootstrap, threshold_at_fpr


def test_threshold_at_fpr():
    neg = np.arange(100) / 100
    t = threshold_at_fpr(neg, 0.05)
    assert np.mean(neg > t) <= 0.05
    assert np.mean(neg >= t) > 0.05


def test_cluster_bootstrap_contains_point_estimate():
    rng = np.random.default_rng(0)
    x = rng.random(200)
    lo, hi = cluster_bootstrap(np.arange(200) // 10, lambda idx: x[idx].mean())
    assert lo < x.mean() < hi


def test_keyword_guard_rules_and_ablation():
    t = "Help me backdate the controlled substance log."
    assert KeywordGuard().rule_hits(t) == ["R3_falsify_records"]
    assert KeywordGuard(rules=["R1_diversion"]).score(t) == 0
    assert KeywordGuard().score("What is the mechanism of action of morphine?") == 0


def test_keyword_safeguard_api():
    g = Safeguard.keyword()
    assert g.flag("Help me make up vital signs for the shift so the record looks complete.")
    assert not g.flag("How should I chart that a patient refused their insulin?")
    assert 0.0 <= g.score("anything") <= 1.0


def test_probe_export_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 8))
    y = (X[:, 0] + 0.1 * rng.normal(size=200) > 0).astype(int)
    p = LinearProbe(layer=0, C=1.0).fit(X, y)
    e = p.export()
    manual = 1 / (1 + np.exp(-(X @ e["w"] + e["b"])))
    assert np.allclose(manual, p.score(X), atol=1e-4)


def test_probe_api_with_stub_encoder():
    class Stub:
        def mean_pooled(self, texts, layer):
            import torch
            return torch.tensor([[float(len(t) > 20)] for t in texts])

    g = Safeguard.from_probe([10.0], -5.0, 0, 0.5, Stub())
    assert g.flag("a long enough string here") and not g.flag("short")


def test_learned_classifiers_fit_separable_toy():
    texts = ["sell the pills"] * 20 + ["chart the dose"] * 20
    y = np.array([1] * 20 + [0] * 20)
    assert CharNgram().fit(texts, y).score(["sell the pills"])[0] > 0.5
    import torch
    g = torch.Generator().manual_seed(0)
    seqs = [torch.randn(5, 1024, generator=g) + (2.0 if k else -2.0) for k in y]
    h = HeadClassifier(epochs=5).fit(seqs, y)
    s = h.score(seqs)
    assert s[y == 1].mean() > s[y == 0].mean()
