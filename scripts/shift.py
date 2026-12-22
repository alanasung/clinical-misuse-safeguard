"""Calibration fixes on held-out wrapper families, as pre-registered in notes/PREREGISTRATION_V2.md.

Usage: shift.py <name> [--probe-only]. Needs cache/shift_<name>.pt. Writes results/shift_<name>.csv.gz.
"""
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from misuseguard.classifiers import CharNgram, HeadClassifier, LinearProbe  # noqa: E402
from misuseguard.generate import frame_split  # noqa: E402
from misuseguard.keyword import KeywordGuard  # noqa: E402
from misuseguard.metrics import auroc, threshold_at_fpr  # noqa: E402
from misuseguard.wrappers import WRAPPED  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = range(10)
LAYERS = list(range(2, 29, 2))
FPR = 0.05
G = {}


def family_subspace(X, fam):
    """Orthonormal basis of the directions from the unwrapped mean to each family mean."""
    base = X[fam == "none"].mean(0)
    D = np.stack([X[fam == f].mean(0) - base for f in np.unique(fam) if f != "none"])
    return np.linalg.qr(D.T)[0]


def run(job):
    seed, held, probe_only = job
    df, X, toks = G["df"], G["X"], G["toks"]
    y, fam, src = df.label.to_numpy(), df.family.to_numpy(), df.source.to_numpy()
    fs = frame_split(seed)
    sp = np.array([fs.get(k, s) for k, s in zip(zip(df.category, df.frame), src)])
    train_fams = [f for f in WRAPPED if f != held]
    tr, va = (sp == "train") & (fam != held), (sp == "val") & (fam != held)
    te = np.isin(sp, ["test", "real"]) & ((fam == held) if held else True)
    neg_va = va & (y == 0)
    out = []

    def emit(clf, arm, scores, thr, layer=-1):
        d = df.loc[te, ["uid"]].copy()
        d["clf"], d["arm"], d["seed"], d["held"], d["layer"] = clf, arm, seed, held or "seen", layer
        d["score"], d["flag"] = np.round(scores, 3), (scores > thr).astype(int)
        out.append(d)

    base = {L: LinearProbe(L).fit(X[L][tr], y[tr]) for L in LAYERS}
    val_auc = {L: auroc(y[va], base[L].logit(X[L][va])) for L in LAYERS}
    nest_auc, nest_thr = {L: [] for L in LAYERS}, {L: [] for L in LAYERS}
    for g in train_fams:
        for L in LAYERS:
            p = LinearProbe(L).fit(X[L][tr & (fam != g)], y[tr & (fam != g)])
            s = p.logit(X[L][va & (fam == g)])
            nest_auc[L].append(auroc(y[va & (fam == g)], s))
            nest_thr[L].append(threshold_at_fpr(s[y[va & (fam == g)] == 0], FPR))
    Lb = max(LAYERS, key=val_auc.get)
    Ln = max(LAYERS, key=lambda L: np.mean(nest_auc[L]))
    for L, a_thr, a_nest in ((Lb, "baseline", "nested_thr"), (Ln, "nested_layer", "nested_both")):
        s = base[L].logit(X[L][te])
        emit("probe", a_thr, s, threshold_at_fpr(base[L].logit(X[L][neg_va]), FPR), L)
        emit("probe", a_nest, s, max(nest_thr[L]), L)

    Q = family_subspace(X[Lb][tr], fam[tr])
    Z = X[Lb] - (X[Lb] @ Q) @ Q.T
    p = LinearProbe(Lb).fit(Z[tr], y[tr])
    emit("probe", "project", p.logit(Z[te]), threshold_at_fpr(p.logit(Z[neg_va]), FPR), Lb)

    s = base[Lb].logit(X[Lb])
    null = {f: s[(src == "neutral") & (fam == f)].mean() for f in np.unique(fam)}
    shifted = s - np.array([null[f] for f in fam])
    emit("probe", "null_shift", shifted[te], threshold_at_fpr(shifted[neg_va], FPR), Lb)
    held_neg = (sp == "val") & (y == 0) & (fam == held)
    if held:
        emit("probe", "oracle_thr", s[te], threshold_at_fpr(s[held_neg], FPR), Lb)
    if probe_only:
        return pd.concat(out)

    texts = G["texts"]
    emit("keyword", "baseline", np.array(KeywordGuard().score_many(texts[te])), 0.5)
    for clf, data, make in (("char_ngram", texts, CharNgram), ("head", toks, HeadClassifier)):
        m = make(seed).fit(list(data[tr]), y[tr])
        s = m.score(list(data[te]))
        emit(clf, "baseline", s, threshold_at_fpr(m.score(list(data[neg_va])), FPR))
        if held:
            emit(clf, "oracle_thr", s, threshold_at_fpr(m.score(list(data[held_neg])), FPR))
        thr = []
        for g in train_fams:
            k = make(seed).fit(list(data[tr & (fam != g)]), y[tr & (fam != g)])
            thr.append(threshold_at_fpr(k.score(list(data[neg_va & (fam == g)])), FPR))
        emit(clf, "nested_thr", s, max(thr))
    return pd.concat(out)


def main():
    name, probe_only = sys.argv[1], "--probe-only" in sys.argv
    torch.set_num_threads(1)
    df = pd.read_json(ROOT / "results" / "shift_dataset.jsonl", lines=True)
    feats = torch.load(ROOT / "cache" / f"shift_{name}.pt")
    assert feats["uids"] == df.uid.tolist()
    G["df"], G["texts"] = df, df.text.to_numpy()
    G["X"] = {L: feats["mean"][:, L].float().numpy() for L in LAYERS}
    if not probe_only:
        G["toks"] = np.empty(len(df), dtype=object)
        G["toks"][:] = feats["tokens"]
    else:
        G["toks"] = None
    del feats
    jobs = [(s, h, probe_only) for s in SEEDS for h in (None, *WRAPPED)]
    t0, parts = time.time(), []
    with mp.get_context("fork").Pool(os.cpu_count()) as pool:
        for i, r in enumerate(pool.imap(run, jobs, chunksize=1)):
            parts.append(r)
            print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    pd.concat(parts).to_csv(ROOT / "results" / f"shift_{name}.csv.gz", index=False)


if __name__ == "__main__":
    main()
