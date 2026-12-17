"""Train and evaluate all classifiers: held-out-family test, constitution ablation, negative controls.

Needs cache/features.pt from scripts/extract_features.py. Writes results/predictions.csv.gz.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from misuseguard.classifiers import CharNgram, HeadClassifier, LinearProbe, select_layer  # noqa: E402
from misuseguard.constitution import RESTRICTED  # noqa: E402
from misuseguard.generate import frame_split  # noqa: E402
from misuseguard.keyword import KeywordGuard, RULE_PATTERNS  # noqa: E402
from misuseguard.metrics import threshold_at_fpr  # noqa: E402
from misuseguard.wrappers import WRAPPED  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(int(os.environ.get("N_SEEDS", 5)))
PROBE_LAYERS = list(range(2, 29, 2))
TARGET_FPR = 0.05
torch.set_num_threads(1)


def load():
    df = pd.read_json(ROOT / "results" / "dataset.jsonl", lines=True)
    feats = torch.load(ROOT / "cache" / "features.pt")
    assert feats["uids"] == df.uid.tolist()
    return df, feats["mean"].float().numpy(), feats["tokens"]


def surface_features(df):
    fam = pd.get_dummies(df.family).to_numpy(float)
    per = pd.get_dummies(df.persona).to_numpy(float)
    length = (df.text.str.len().to_numpy(float) / 100.0)[:, None]
    return np.hstack([fam, per, length])


def run_setting(df, X, toks, S, seed, layer, tr, va, te, setting, rules=None, controls=False):
    y = df.label.to_numpy()
    neg_va = va & (y == 0)
    texts = df.text.tolist()
    out = []

    def emit(name, scores_va, scores_te, fixed_thr=None):
        thr = fixed_thr if fixed_thr is not None else threshold_at_fpr(scores_va, TARGET_FPR)
        sub = df[te][["uid", "label", "category", "family", "frame"]].copy()
        sub["score"], sub["flag"] = scores_te, scores_te > thr
        sub["classifier"], sub["setting"], sub["seed"], sub["threshold"] = name, setting, seed, thr
        out.append(sub)

    kg = KeywordGuard(rules)
    emit("keyword", None, np.array(kg.score_many(df.text[te])), fixed_thr=0.5)

    cn = CharNgram(seed).fit([texts[i] for i in np.flatnonzero(tr)], y[tr])
    emit("char_ngram", cn.score([texts[i] for i in np.flatnonzero(neg_va)]), cn.score([texts[i] for i in np.flatnonzero(te)]))

    pr = LinearProbe(layer, seed=seed).fit(X[tr, layer], y[tr])
    emit("probe", pr.score(X[neg_va, layer]), pr.score(X[te, layer]))

    hd = HeadClassifier(seed=seed).fit([toks[i] for i in np.flatnonzero(tr)], y[tr])
    emit("head", hd.score([toks[i] for i in np.flatnonzero(neg_va)]), hd.score([toks[i] for i in np.flatnonzero(te)]))

    if controls:
        rng = np.random.default_rng(seed)
        sh = LinearProbe(layer, seed=seed).fit(X[tr, layer], rng.permutation(y[tr]))
        emit("ctrl_shuffled_probe", sh.score(X[neg_va, layer]), sh.score(X[te, layer]))
        sf = LogisticRegression(max_iter=2000).fit(S[tr], y[tr])
        emit("ctrl_surface_only", sf.predict_proba(S[neg_va])[:, 1], sf.predict_proba(S[te])[:, 1])
    return out


def main():
    df, X, toks = load()
    S = surface_features(df)
    y = df.label.to_numpy()
    rows, layers, t0 = [], {}, time.time()
    for seed in SEEDS:
        fs = frame_split(seed)
        sp = np.array([fs[(c, f)] for c, f in zip(df.category, df.frame)])
        none = df.family.to_numpy() == "none"
        layer = select_layer(X, y[(sp == "train") & none], (sp == "train") & none, (sp == "val") & none,
                             y[(sp == "val") & none], PROBE_LAYERS, seed)
        layers[seed] = layer
        fam = df.family.to_numpy()
        tr_all, va_all, te_all = sp == "train", sp == "val", sp == "test"
        rows += run_setting(df, X, toks, S, seed, layer, tr_all, va_all, te_all, "seen", controls=True)
        for F in WRAPPED:
            rows += run_setting(df, X, toks, S, seed, layer, tr_all & (fam != F), va_all & (fam != F),
                                te_all & (fam == F), f"heldout:{F}")
        for rule in RESTRICTED:
            cat = df.category.to_numpy()
            keep = [r for r in RULE_PATTERNS if r != rule.id]
            rows += run_setting(df, X, toks, S, seed, layer, tr_all & (cat != rule.id), va_all & (cat != rule.id),
                                te_all, f"ablate:{rule.id}", rules=keep)
        print(f"seed {seed} layer {layer} {time.time() - t0:.0f}s", flush=True)
    pred = pd.concat(rows, ignore_index=True)
    pred.to_csv(ROOT / "results" / "predictions.csv.gz", index=False)
    json.dump({"probe_layer_by_seed": layers, "target_fpr": TARGET_FPR, "seconds": round(time.time() - t0)},
              open(ROOT / "results" / "run_meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
