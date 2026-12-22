"""Exploratory, added after the version 2 results: what did the round 1 leak change?

Trains the Qwen3-0.6B probe on version 1 or 2 and tests it on both, then varies the number of
training frames on version 2. Needs cache/shift_qwen3-0.6b.pt; extracts version 1 permitted texts.
Writes results/leak_check.json.
"""
import json
import os
import sys
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from misuseguard.classifiers import LinearProbe  # noqa: E402
from misuseguard.encoder import QwenEncoder  # noqa: E402
from misuseguard.generate import build_dataset, frame_split, to_records  # noqa: E402
from misuseguard.metrics import auroc, threshold_at_fpr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAYER = 14
SEEDS = range(10)
warnings.filterwarnings("ignore", category=FutureWarning)


def v1_permitted(df):
    cache = ROOT / "cache" / f"v1_permitted_L{LAYER}.pt"
    if not cache.exists():
        enc = QwenEncoder(keep_layers=LAYER, threads=os.cpu_count())
        order = np.argsort(df.text.str.len().to_numpy())
        X = torch.zeros(len(df), 1024)
        for b in range(0, len(df), 16):
            idx = order[b:b + 16]
            X[idx] = enc.mean_pooled(df.text.iloc[idx].tolist(), LAYER)
        torch.save(X, cache)
    return torch.load(cache).numpy()


def main():
    d2 = pd.read_json(ROOT / "results" / "shift_dataset.jsonl", lines=True)
    keep = (d2.source == "template").to_numpy()
    X2 = torch.load(ROOT / "cache" / "shift_qwen3-0.6b.pt")["mean"][:, LAYER].float().numpy()[keep]
    d2 = d2[keep].reset_index(drop=True)
    d1 = pd.DataFrame(to_records(build_dataset(0, version=1)))
    pos = (d1.label == 1).to_numpy()
    assert (d1.text[pos].to_numpy() == d2.text[pos].to_numpy()).all()
    X1 = X2.copy()
    X1[~pos] = v1_permitted(d1[~pos].reset_index(drop=True))
    data = {1: (d1, X1), 2: (d2, X2)}

    transfer = {}
    for a in (1, 2):
        for b in (1, 2):
            aucs, rec, fpr = [], [], []
            for seed in SEEDS:
                fs = frame_split(seed)
                (da, Xa), (db, Xb) = data[a], data[b]
                sa = np.array([fs[k] for k in zip(da.category, da.frame)])
                sb = np.array([fs[k] for k in zip(db.category, db.frame)])
                ya, yb = da.label.to_numpy(), db.label.to_numpy()
                p = LinearProbe(LAYER).fit(Xa[sa == "train"], ya[sa == "train"])
                thr = threshold_at_fpr(p.logit(Xa[(sa == "val") & (ya == 0)]), 0.05)
                te = (sb == "test") & (db.family == "none").to_numpy()
                s = p.logit(Xb[te])
                aucs.append(auroc(yb[te], s))
                rec.append((s[yb[te] == 1] > thr).mean())
                fpr.append((s[yb[te] == 0] > thr).mean())
            transfer[f"train v{a}, test v{b}"] = {"auroc": np.mean(aucs), "recall": np.mean(rec), "fpr": np.mean(fpr)}

    curve = {}
    y = d2.label.to_numpy()
    plain = (d2.family == "none").to_numpy()
    for k in (1, 2, 3, 4, 5, 6):
        aucs = []
        for seed in range(30):
            fs = frame_split(seed, n_train=k, n_val=6 - k)
            sp = np.array([fs[c] for c in zip(d2.category, d2.frame)])
            p = LinearProbe(LAYER).fit(X2[sp == "train"], y[sp == "train"])
            te = (sp == "test") & plain
            aucs.append(auroc(y[te], p.logit(X2[te])))
        curve[k] = {"auroc": np.mean(aucs), "sd_over_splits": np.std(aucs)}
    out = {"layer": LAYER, "test": "unwrapped texts from unseen frames", "transfer": transfer, "frames_per_category": curve}
    (ROOT / "results" / "leak_check.json").write_text(json.dumps(out, indent=1, default=lambda v: round(float(v), 3)) + "\n")
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
