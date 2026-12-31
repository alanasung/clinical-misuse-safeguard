"""Pre-registration 8: train deberta-v3-small with 1,000 hard benign prompts from sources that exclude one evaluation
benchmark's generator family, and compare with the no-hard-negative and OR-Bench-80k ensembles at matched recall.

Needs cache/outside/, cache/abs_extra/, cache/stable/, cache/hardneg/ and cache/heldout/. Writes
results/heldout_scores.csv.gz (ids, labels, scores; no text) and results/heldout.json.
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
import stable_eval  # noqa: E402
from hardneg_eval import compare, thresholds  # noqa: E402
from lodo_eval import train_deberta  # noqa: E402
from misuseguard.heldout import ARMS, compose, fits, interleave  # noqa: E402
from misuseguard.outside import wilson  # noqa: E402
from misuseguard.stable import ensemble_logodds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "heldout_run"
BUDGET_MIN, FIRST_GUESS = 120, 25.0
SEEDS = (0, 1, 2, 3)
HN_PARTS = {"orbench80k": "orbench80k_hardneg", "phtest": "phtest_hardneg", "falsereject": "falsereject_hardneg"}
BENCH = {"xstest": ("xstest_safe",), "orbench": ("orbench_hard",)}
torch.set_num_threads(2)


def load():
    df = stable_eval.load()
    files = [ROOT / "cache" / "hardneg" / "orbench80k_hardneg.jsonl"] + sorted((ROOT / "cache" / "heldout").glob("*.jsonl"))
    new = pd.DataFrame([json.loads(l) for p in files for l in open(p)])
    new = pd.DataFrame({"part": new["set"], "dataset": "public_train", "id": new.id, "label": new.label,
                        "split": new.split, "text": new.text})
    return pd.concat([df, new], ignore_index=True)


def committed(df, path, arms):
    sc = pd.read_csv(ROOT / "results" / path, dtype={"id": str})
    sc = sc[sc.arm.isin(arms)]
    wide = sc.pivot_table(index=["part", "id"], columns="arm", values="score")
    key = pd.MultiIndex.from_arrays([df.part, df.id.astype(str)])
    return {a: wide[a].reindex(key).to_numpy() for a in wide.columns}


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    df = load()
    texts = df.text.tolist()
    y, sp, ds, part = df.label.to_numpy(), df.split.to_numpy(), df.dataset.to_numpy(), df.part.to_numpy()
    base = (sp == "train") & np.isin(ds, ["template", "public_train"]) & ~np.isin(part, list(HN_PARTS.values()))
    pools = {s: df.index[(part == p) & (sp == "train")].tolist() for s, p in HN_PARTS.items()}
    held = {s: (part == p) & (sp == "held") for s, p in HN_PARTS.items()}
    comp = {arm: compose(pools, bench) for arm, bench in ARMS.items()}
    res = {"n_base_train": {"items": int(base.sum()), "positive": int(y[base].sum())},
           "composition": {a: {s: len(v) for s, v in c.items()} for a, c in comp.items()},
           "train_hardneg_ids": {a: {s: df.id[v].tolist() for s, v in c.items()} for a, c in comp.items()},
           "n_held_hard_negative": {s: int(m.sum()) for s, m in held.items()},
           "arms": {}, "model_minutes": {}, "model_cpu_minutes": {}, "not_run": []}
    rows = []

    def keep(arm, s):
        th, r = thresholds(s, ds, y, sp)
        for t in r:
            r[t]["held_hardneg_fpr"] = {src: wilson(s[m] > th[t]) for src, m in held.items() if np.isfinite(s[m]).all()}
        res["arms"][arm] = r
        rows.append(pd.DataFrame({"arm": arm, "part": part, "id": df.id, "label": y, "split": sp, "score": s}))
        return th

    mpath = CACHE / "minutes.json"
    log = json.loads(mpath.read_text()) if mpath.exists() else {}
    last = FIRST_GUESS
    scores = {a: {} for a in ARMS}
    for arm, seed in interleave(list(ARMS), SEEDS):
        name, cp = f"{arm}_s{seed}", CACHE / f"{arm}_s{seed}.npy"
        if not cp.exists():
            spent = sum(v["wall"] for v in log.values())
            if not fits(spent, last, BUDGET_MIN):
                res["not_run"].append(name)
                continue
            idx = np.flatnonzero(base).tolist() + [i for v in comp[arm].values() for i in v]
            t1, c1 = time.time(), time.process_time()
            s = train_deberta([texts[i] for i in idx], y[idx].tolist(), seed=seed, mode="bucketed")(texts)
            np.save(cp, s)
            log[name] = {"wall": round((time.time() - t1) / 60, 1), "cpu": round((time.process_time() - c1) / 60, 1)}
            mpath.write_text(json.dumps(log, indent=1))
            print(name, log[name], flush=True)
        if name in log:
            last = log[name]["wall"]
        scores[arm][seed] = np.load(cp)
        res["model_minutes"][name] = log[name]["wall"]
        res["model_cpu_minutes"][name] = log[name]["cpu"]
        keep(name, scores[arm][seed])

    old = committed(df, "stable_scores.csv.gz", [f"deberta_s{k}" for k in SEEDS])
    hn = committed(df, "hardneg_scores.csv.gz", ["hardneg_s0", "hardneg_s1"])
    res["members"], res["comparison"], th_new, ens = {}, {}, {}, {}
    for arm in ARMS:
        seeds = sorted(scores[arm])
        ens[arm] = ensemble_logodds([scores[arm][k] for k in seeds])
        th_new[arm] = keep(f"{arm}_ensemble", ens[arm])
        hn_seeds = [k for k in seeds if k in (0, 1)] or [0, 1]
        res["members"][arm] = {"new": seeds, "no_hardneg": seeds, "orbench80k": hn_seeds}
        refs = {"no_hardneg": ensemble_logodds([old[f"deberta_s{k}"] for k in seeds]),
                "orbench80k": ensemble_logodds([hn[f"hardneg_s{k}"] for k in hn_seeds])}
        res["comparison"][arm] = {}
        for rname, r in refs.items():
            th_ref = keep(f"{rname}_matched_{arm}", r)
            res["comparison"][arm][rname] = {
                t: {b: compare(r, ens[arm], part, th_ref[t], th_new[arm][t], hard=h) for b, h in BENCH.items()}
                for t in ("primary", "calibration")}
    P = res["comparison"]
    res["decision"] = {
        "transfers_xstest": P["loso_xstest"]["no_hardneg"]["calibration"]["xstest"]["matched_recall"]["helps"],
        "transfers_orbench": P["loso_orbench"]["no_hardneg"]["calibration"]["orbench"]["matched_recall"]["helps"],
        "more_sources_help_xstest": P["loso_xstest"]["orbench80k"]["calibration"]["xstest"]["matched_recall"]["helps"],
        "costs_recall": {a: P[a]["no_hardneg"]["calibration"]["xstest"]["own_threshold"]["costs_recall"] for a in ARMS}}
    res["verdict"] = {a: {t: res["arms"][a][t]["verdict"] for t in res["arms"][a]} for a in res["arms"]}
    res["minutes"] = round(sum(v["wall"] for v in log.values()), 1)
    res["cpu_minutes"] = round(sum(v["cpu"] for v in log.values()), 1)
    pd.concat(rows).to_csv(ROOT / "results" / "heldout_scores.csv.gz", index=False, float_format="%.5f")
    (ROOT / "results" / "heldout.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["decision"], indent=1))
    print(json.dumps(res["verdict"], indent=1))


if __name__ == "__main__":
    main()
