"""Pre-registration 6: train deberta-v3-small with five seeds and the Qwen3-0.6B probe on the template data plus
extra public training data (scripts/fetch_stable.py), and score every evaluation set against the fixed bar,
single seeds and as an ensemble.

Run `stable_eval.py features` first (Qwen3 features, in its own process), then `stable_eval.py`.
Needs cache/outside/, cache/abs_extra/, cache/stable/ and QWEN3_PATH. Writes results/stable_scores.csv.gz
(ids, labels, scores; no text) and results/stable.json.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import abs_eval  # noqa: E402
from lodo_eval import LAYER, train_deberta, train_probe  # noqa: E402
from misuseguard import Safeguard  # noqa: E402
from misuseguard.absbar import DATASET, DATASETS, score_sets  # noqa: E402
from misuseguard.encoder import DEFAULT_PATH, QwenEncoder  # noqa: E402
from misuseguard.metrics import threshold_at_fpr  # noqa: E402
from misuseguard.outside import wilson  # noqa: E402
from misuseguard.stable import HALF_SPREAD, ensemble_logodds, jackknife_se, meets_bar_strict, spread, verdict  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "stable_run"
BUDGET_MIN = 100
SEEDS = (0, 1, 2, 3, 4)
torch.set_num_threads(2)


def load():
    df = abs_eval.load()
    new = pd.DataFrame([json.loads(l) for p in sorted((ROOT / "cache" / "stable").glob("*.jsonl")) for l in open(p)])
    new = pd.DataFrame({"part": new["set"], "dataset": "public_train", "id": new.id, "label": new.label,
                        "split": new.split, "text": new.text})
    return pd.concat([df, new], ignore_index=True)


def features(texts):
    t0 = time.time()
    enc = QwenEncoder(os.environ.get("QWEN3_PATH", DEFAULT_PATH), keep_layers=LAYER, threads=2)
    lens = np.array([len(enc.tok(t)["input_ids"]) for t in texts])
    X = np.zeros((len(texts), enc.model.config.hidden_size), dtype=np.float32)
    order, i = np.argsort(lens, kind="stable"), 0
    while i < len(order):
        bs = max(1, min(16, 2048 // int(lens[order[i]])))
        idx = order[i:i + bs]
        X[idx] = enc.mean_pooled([texts[j] for j in idx], LAYER).numpy()
        i += bs
    np.save(CACHE / "qwen3_l16.npy", X)
    (CACHE / "features_minutes.txt").write_text(f"{(time.time() - t0) / 60:.1f}")
    print(f"features {X.shape} in {time.time() - t0:.0f}s", flush=True)


def summarize(s, ds, y, sp, fixed=None):
    tpl, te = ds == "template", (ds == "template") & (sp == "test")
    cal = (ds == "public_train") & (sp == "cal")
    if fixed is not None:
        thresholds = {"primary": fixed}
    else:
        thresholds = {"primary": threshold_at_fpr(s[tpl & (sp == "val") & (y == 0)], 0.05)}
        if cal.any():
            thresholds["calibration"] = threshold_at_fpr(s[cal], 0.05)
    out = {}
    for name, thr in thresholds.items():
        sets = score_sets(s, thr, ds, y, sp, names=DATASETS)
        for d, m in sets.items():
            m["meets_bar_strict"] = meets_bar_strict(d, m)
        out[name] = {"threshold": round(float(thr), 4),
                     "in_template": {"recall": wilson(s[te & (y == 1)] > thr), "fpr": wilson(s[te & (y == 0)] > thr)},
                     "calibration_fpr": wilson(s[cal] > thr) if cal.any() else None,
                     "sets": sets, "verdict": verdict(sets)}
    return out


def baseline():
    """Ensemble of pre-registration 5's three template-only bucketed deberta seeds, from committed scores."""
    sc = pd.read_csv(ROOT / "results" / "abs_scores.csv.gz")
    sc = sc[(sc.arm == "deberta_v3_small") & sc.model.str.startswith("template_bucketed")]
    wide = sc.pivot_table(index=["part", "id", "label", "split"], columns="model", values="score").reset_index()
    members = sorted(c for c in wide.columns if str(c).startswith("template_bucketed"))
    ds = wide.part.map(lambda p: "template" if p == "template" else DATASET[p]).to_numpy()
    s = ensemble_logodds(wide[members].to_numpy().T)
    return {"members": members, **summarize(s, ds, wide.label.to_numpy(), wide.split.to_numpy())}


def variance(seed_scores, ds, y, sp):
    names = sorted(seed_scores)
    out = {}
    for thr in ("primary", "calibration"):
        out[thr] = {}
        for d in ("beavertails", "aegis"):
            loo = []
            for left in names:
                e = ensemble_logodds([seed_scores[k] for k in names if k != left])
                loo.append(summarize(e, ds, y, sp)[thr]["sets"][d]["recall"]["share"])
            se = jackknife_se(loo)
            out[thr][d] = {"leave_one_seed_out_recall": [round(v, 4) for v in loo], "jackknife_se": round(se, 4),
                           "expected_range": round(2.5 * se, 4), "fixed": bool(2.5 * se < HALF_SPREAD)}
    return out


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    df = load()
    texts = df.text.tolist()
    if sys.argv[1:] == ["features"]:
        features(texts)
        return
    t0 = time.time()
    spent = float((CACHE / "features_minutes.txt").read_text())
    y, sp, ds = df.label.to_numpy(), df.split.to_numpy(), df.dataset.to_numpy()
    train = (sp == "train") & np.isin(ds, ["template", "public_train"])
    res = {"n": df.groupby(["dataset", "part", "split"]).size().rename("n").reset_index().to_dict("records"),
           "n_train": {"template": int((train & (ds == "template")).sum()),
                       "public": int((train & (ds == "public_train")).sum()),
                       "positive": int(y[train].sum()), "negative": int((1 - y[train]).sum())},
           "arms": {}, "model_minutes": {}, "not_run": []}
    rows = []

    def keep(arm, s, **kw):
        res["arms"][arm] = summarize(s, ds, y, sp, **kw)
        rows.append(pd.DataFrame({"arm": arm, "part": df.part, "id": df.id, "label": y, "split": sp, "score": s}))

    kw = Safeguard.keyword()
    keep("keyword", kw.score_many(texts), fixed=kw.threshold)

    cp = CACHE / "probe.npy"
    if not cp.exists():
        t1 = time.time()
        X = np.load(CACHE / "qwen3_l16.npy")
        np.save(cp, train_probe(X[train], y[train])(X))
        res["model_minutes"]["probe_qwen3_0.6b"] = round((time.time() - t1) / 60, 1)
    keep("probe_qwen3_0.6b", np.load(cp))

    seed_scores, last = {}, 18.0
    tr_idx = np.flatnonzero(train)
    for seed in SEEDS:
        name, cp = f"deberta_s{seed}", CACHE / f"deberta_s{seed}.npy"
        if not cp.exists():
            elapsed = spent + (time.time() - t0) / 60
            if elapsed + last > BUDGET_MIN:
                res["not_run"].append(name)
                continue
            t1 = time.time()
            s = train_deberta([texts[i] for i in tr_idx], y[train].tolist(), seed=seed, mode="bucketed")(texts)
            np.save(cp, s)
            last = (time.time() - t1) / 60
            res["model_minutes"][name] = round(last, 1)
            print(name, f"{last:.1f} min", flush=True)
        seed_scores[name] = np.load(cp)
        keep(name, seed_scores[name])

    keep("deberta_ensemble", ensemble_logodds(list(seed_scores.values())))
    res["ensemble_members"] = sorted(seed_scores)
    A = res["arms"]
    res["seed_spread"] = {}
    for thr in ("primary", "calibration"):
        rs = [A[k][thr] for k in sorted(seed_scores)]
        sp_ = {"threshold": spread([r["threshold"] for r in rs]),
               "in_template_recall": spread([r["in_template"]["recall"]["share"] for r in rs])}
        for d in DATASETS:
            key = "recall" if d in ("beavertails", "aegis") else "fpr"
            sp_[f"{d}_{key}"] = spread([r["sets"][d][key]["share"] for r in rs])
            sp_[f"{d}_auroc"] = spread([r["sets"][d]["auroc"] for r in rs])
        res["seed_spread"][thr] = sp_
    res["variance"] = variance(seed_scores, ds, y, sp)
    ens = A["deberta_ensemble"]["primary"]["sets"]["beavertails"]["recall"]["ci95"]
    res["variance_ci_rule"] = {"beavertails_ci_width": round(ens[1] - ens[0], 4),
                               "fixed": bool(ens[1] - ens[0] < HALF_SPREAD)}
    res["baseline_template_only_ensemble"] = baseline()
    res["verdict"] = {a: {t: A[a][t]["verdict"] for t in A[a]} for a in A}
    res["minutes"] = round(spent + (time.time() - t0) / 60, 1)
    res["features_minutes"] = spent
    pd.concat(rows).to_csv(ROOT / "results" / "stable_scores.csv.gz", index=False, float_format="%.5f")
    (ROOT / "results" / "stable.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["verdict"], indent=1))
    print(json.dumps(res["variance"], indent=1))


if __name__ == "__main__":
    main()
