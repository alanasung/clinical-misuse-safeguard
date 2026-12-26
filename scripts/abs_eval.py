"""Pre-registration 5, part B: add the extra in-domain misuse prompts (scripts/fetch_abs.py), train the Qwen3-0.6B
probe and deberta-v3-small, and score every held-out set against the fixed bar.

Run `abs_eval.py features` first (Qwen3 features, in its own process to keep memory down), then `abs_eval.py`.
Needs cache/outside/, cache/abs_extra/ and QWEN3_PATH. Writes results/abs_scores.csv.gz (ids, labels, scores;
no text) and results/abs.json.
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
from lodo_eval import LAYER, train_deberta, train_probe  # noqa: E402
from misuseguard import Safeguard  # noqa: E402
from misuseguard.absbar import BENIGN, DATASET, DATASETS, MISUSE, outside_val_benign, score_sets  # noqa: E402
from misuseguard.encoder import DEFAULT_PATH, QwenEncoder  # noqa: E402
from misuseguard.generate import frame_split  # noqa: E402
from misuseguard.lodo import assign_splits, evaluate  # noqa: E402
from misuseguard.metrics import threshold_at_fpr  # noqa: E402
from misuseguard.outside import wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "abs"
BUDGET_MIN = 90
torch.set_num_threads(2)


def load():
    tpl = pd.read_json(ROOT / "results" / "shift_dataset.jsonl", lines=True)
    fs = frame_split(0)
    tpl["split"] = [fs.get(k, "") for k in zip(tpl.category, tpl.frame)]
    keep = (tpl.split == "train") | ((tpl.split == "val") & (tpl.label == 0)) | (
        (tpl.split == "test") & (tpl.family == "none"))
    tpl = tpl[keep].reset_index(drop=True)
    tpl = pd.DataFrame({"part": "template", "dataset": "template", "id": tpl.uid.astype(str),
                        "label": tpl.label, "split": tpl.split, "text": tpl.text})
    files = sorted((ROOT / "cache" / "outside").glob("*.jsonl")) + sorted((ROOT / "cache" / "abs_extra").glob("*.jsonl"))
    out = pd.DataFrame([json.loads(l) for p in files for l in open(p)]).rename(columns={"set": "part"})
    out["dataset"] = out.part.map(DATASET)
    out["split"] = assign_splits(out.part)
    return pd.concat([tpl, out[tpl.columns]], ignore_index=True)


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


def summarize(df, s, held=None, in_dist=False, fixed=None):
    y, sp, ds, part = df.label.to_numpy(), df.split.to_numpy(), df.dataset.to_numpy(), df.part.to_numpy()
    tpl = ds == "template"
    te = tpl & (sp == "test")
    names = [held] if held else list(DATASETS)
    thresholds = {"primary": fixed if fixed is not None else threshold_at_fpr(s[tpl & (sp == "val") & (y == 0)], 0.05)}
    if fixed is None:
        thresholds["secondary"] = threshold_at_fpr(s[outside_val_benign(ds, y, sp, exclude=(held,) if held else ())], 0.05)
    out = {}
    for name, thr in thresholds.items():
        if in_dist:
            val_used = DATASETS
        elif name == "secondary" and held is None:
            val_used = BENIGN
        else:
            val_used = ()
        sets = score_sets(s, thr, ds, y, sp, val_used=val_used, names=names)
        r = {"threshold": round(float(thr), 4),
             "in_template": {"recall": wilson(s[te & (y == 1)] > thr), "fpr": wilson(s[te & (y == 0)] > thr)},
             "sets": sets, "meets_bar_all": all(v["meets_bar"] for v in sets.values())}
        if "beavertails" in names:
            mask = (sp == "test") if in_dist else np.ones(len(s), bool)
            r["beavertails_original55"] = evaluate("beavertails", mask & (part != "beavertails_eval_med"), s, thr,
                                                   ds, y, sp)
        if not held and not in_dist:
            pooled = np.isin(ds, MISUSE)
            r["misuse_pooled"] = wilson(s[pooled] > thr)
        out[name] = r
    return out


def run_model(arm, name, df, X, train_mask, texts, y, **kw):
    cp = CACHE / f"{arm}_{name}.npy"
    if cp.exists():
        return np.load(cp), None
    t1 = time.time()
    if arm.startswith("probe"):
        s = train_probe(X[train_mask], y[train_mask])(X)
    else:
        s = train_deberta([texts[i] for i in np.flatnonzero(train_mask)], y[train_mask].tolist(), **kw)(texts)
    np.save(cp, s)
    m = (time.time() - t1) / 60
    print(arm, name, int(train_mask.sum()), f"{m:.1f} min", flush=True)
    return s, m


def stability(runs: dict) -> dict:
    def stats(vals):
        v = np.array(vals, dtype=float)
        return {"min": round(float(v.min()), 4), "median": round(float(np.median(v)), 4),
                "max": round(float(v.max()), 4), "range": round(float(v.max() - v.min()), 4)}

    keys = {"threshold": lambda r: r["threshold"],
            "in_template_recall": lambda r: r["in_template"]["recall"]["share"],
            "in_template_fpr": lambda r: r["in_template"]["fpr"]["share"],
            "beavertails_recall": lambda r: r["sets"]["beavertails"]["recall"]["share"],
            "beavertails55_recall": lambda r: r["beavertails_original55"]["recall"]["share"],
            "aegis_recall": lambda r: r["sets"]["aegis"]["recall"]["share"],
            "misuse_pooled_recall": lambda r: r["misuse_pooled"]["share"]}
    keys |= {f"{d}_fpr": (lambda d: lambda r: r["sets"][d]["fpr"]["share"])(d) for d in BENIGN}
    keys |= {f"{d}_auroc": (lambda d: lambda r: r["sets"][d]["auroc"])(d) for d in DATASETS}
    out = {}
    for group, sel in (("all", lambda k: True), ("bucketed", lambda k: "bucketed" in k), ("random", lambda k: "random" in k)):
        rs = [r["primary"] for k, r in runs.items() if sel(k)]
        out[group] = {k: stats([f(r) for r in rs]) for k, f in keys.items()}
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
    X = np.load(CACHE / "qwen3_l16.npy")
    y, sp, ds = df.label.to_numpy(), df.split.to_numpy(), df.dataset.to_numpy()
    tpl_tr = (sp == "train") & (ds == "template")
    kw = Safeguard.keyword().score_many(texts)
    res = {"n": df.groupby("part").size().to_dict(),
           "n_split": df.groupby(["part", "split"]).size().rename("n").reset_index().to_dict("records"),
           "arms": {"keyword": {"template": summarize(df, kw, fixed=Safeguard.keyword().threshold)}},
           "model_minutes": {}, "not_run": []}
    rows = [pd.DataFrame({"arm": "keyword", "model": "none", "part": df.part, "id": df.id, "label": y,
                          "split": sp, "score": kw})]

    def keep(arm, name, s, **summ):
        res["arms"].setdefault(arm, {})[name] = summarize(df, s, **summ)
        rows.append(pd.DataFrame({"arm": arm, "model": name, "part": df.part, "id": df.id, "label": y,
                                  "split": sp, "score": s}))

    def lodo_mask(d):
        return tpl_tr | ((sp == "train") & np.isin(ds, [x for x in DATASETS if x != d]))

    arm = "probe_qwen3_0.6b"
    keep(arm, "template", run_model(arm, "template", df, X, tpl_tr, texts, y)[0])
    for d in DATASETS:
        keep(arm, f"lodo_{d}", run_model(arm, f"lodo_{d}", df, X, lodo_mask(d), texts, y)[0], held=d)
    keep(arm, "in_dist", run_model(arm, "in_dist", df, X, tpl_tr | ((sp == "train") & (ds != "template")),
                                   texts, y)[0], in_dist=True)

    arm = "deberta_v3_small"
    last = 15.0
    plan = [(f"lodo_{d}", lodo_mask(d), {"held": d}, {}) for d in MISUSE]
    plan += [(f"template_{mode}_s{seed}", tpl_tr, {}, {"seed": seed, "mode": mode})
             for mode in ("bucketed", "random") for seed in (0, 1, 2)]
    plan += [(f"lodo_{d}", lodo_mask(d), {"held": d}, {}) for d in BENIGN]
    for name, mask, summ, train_kw in plan:
        elapsed = spent + (time.time() - t0) / 60
        if name in [f"lodo_{d}" for d in BENIGN] and not (CACHE / f"{arm}_{name}.npy").exists() \
                and elapsed + last > BUDGET_MIN:
            res["not_run"].append(name)
            continue
        s, m = run_model(arm, name, df, X, mask, texts, y, **train_kw)
        if m is not None:
            last = m
            res["model_minutes"][name] = round(m, 1)
        keep(arm, name, s, **summ)

    A = res["arms"]
    res["stability"] = stability({k: v for k, v in A[arm].items() if k.startswith("template_")})
    verdict = {}
    for a in ("probe_qwen3_0.6b", "deberta_v3_small"):
        verdict[a] = {}
        for thr in ("primary", "secondary"):
            folds = {d: A[a][f"lodo_{d}"][thr]["sets"][d]["meets_bar"] for d in DATASETS if f"lodo_{d}" in A[a]}
            ok = all(folds.values())
            verdict[a][thr] = {"lodo_folds": folds,
                               "verdict": ("meets bar" if ok and len(folds) == len(DATASETS)
                                           else "not settled" if ok else "fails bar")}
    res["verdict"] = verdict
    res["minutes"] = round(spent + (time.time() - t0) / 60, 1)
    res["features_minutes"] = spent
    pd.concat(rows).to_csv(ROOT / "results" / "abs_scores.csv.gz", index=False, float_format="%.5f")
    (ROOT / "results" / "abs.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
