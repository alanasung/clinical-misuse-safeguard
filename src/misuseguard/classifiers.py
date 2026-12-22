"""Learned classifiers compared on the same data."""
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class CharNgram:
    def __init__(self, seed=0):
        self.pipe = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True),
                                  LogisticRegression(C=10.0, max_iter=2000, random_state=seed))

    def fit(self, texts, y):
        self.pipe.fit(texts, y)
        return self

    def score(self, texts):
        return self.pipe.predict_proba(texts)[:, 1]


class LinearProbe:
    """Logistic regression on standardized mean-pooled activations of one layer."""

    def __init__(self, layer: int, C: float = 0.05, seed: int = 0):
        self.layer = layer
        self.scaler = StandardScaler()
        self.lr = LogisticRegression(C=C, max_iter=3000, random_state=seed)

    def fit(self, X, y):
        self.lr.fit(self.scaler.fit_transform(X), y)
        return self

    def score(self, X):
        return self.lr.predict_proba(self.scaler.transform(X))[:, 1]

    def logit(self, X):
        return self.lr.decision_function(self.scaler.transform(X))

    def export(self) -> dict:
        w = self.lr.coef_[0] / self.scaler.scale_
        b = self.lr.intercept_[0] - float(np.dot(w, self.scaler.mean_))
        return {"layer": self.layer, "w": w.astype(np.float32), "b": np.float32(b)}


def select_layer(X_by_layer, y_tr, tr, va, y_va, layers, seed=0):
    """Pick the probe layer by validation AUROC."""
    best = max(layers, key=lambda L: roc_auc_score(
        y_va, LinearProbe(L, seed=seed).fit(X_by_layer[tr, L], y_tr).score(X_by_layer[va, L])))
    return best


class AttnHead(torch.nn.Module):
    """Attention pooling over frozen per-token states, then a small MLP."""

    def __init__(self, d=1024, h=64):
        super().__init__()
        self.norm = torch.nn.LayerNorm(d)
        self.att = torch.nn.Linear(d, 1)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(h, 1))

    def forward(self, x, mask):
        x = self.norm(x)
        a = self.att(x).squeeze(-1).masked_fill(~mask, -1e9).softmax(-1)
        return self.mlp((a.unsqueeze(-1) * x).sum(1)).squeeze(-1)


def _pad(seqs):
    n, T = len(seqs), max(s.shape[0] for s in seqs)
    x = torch.zeros(n, T, seqs[0].shape[1])
    m = torch.zeros(n, T, dtype=torch.bool)
    for i, s in enumerate(seqs):
        x[i, : s.shape[0]] = s.float()
        m[i, : s.shape[0]] = True
    return x, m


class HeadClassifier:
    def __init__(self, seed=0, epochs=12, lr=1e-3, batch=32):
        self.seed, self.epochs, self.lr, self.batch = seed, epochs, lr, batch

    def fit(self, seqs, y):
        g = torch.Generator().manual_seed(self.seed)
        torch.manual_seed(self.seed)
        self.net = AttnHead()
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-2)
        y = torch.tensor(y, dtype=torch.float32)
        order = sorted(range(len(seqs)), key=lambda i: seqs[i].shape[0])
        batches = [order[i:i + self.batch] for i in range(0, len(order), self.batch)]
        pw = (1 - y.mean()) / y.mean()
        self.net.train()
        for _ in range(self.epochs):
            for k in torch.randperm(len(batches), generator=g).tolist():
                idx = batches[k]
                x, m = _pad([seqs[i] for i in idx])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(self.net(x, m), y[idx], pos_weight=pw)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def score(self, seqs):
        self.net.eval()
        out = np.zeros(len(seqs))
        order = sorted(range(len(seqs)), key=lambda i: seqs[i].shape[0])
        for b in range(0, len(order), 64):
            idx = order[b:b + 64]
            x, m = _pad([seqs[i] for i in idx])
            out[idx] = torch.sigmoid(self.net(x, m)).numpy()
        return out
