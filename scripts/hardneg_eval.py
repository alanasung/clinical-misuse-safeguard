"""Pre-registration 7: add 1,000 OR-Bench-80k hard benign prompts (scripts/fetch_hardneg.py) to the pre-registration 6
training set, train deberta-v3-small seeds, and compare the ensemble with pre-registration 6's at matched recall.

Needs cache/outside/, cache/abs_extra/, cache/stable/ and cache/hardneg/. Writes results/hardneg_scores.csv.gz
(ids, labels, scores; no text) and results/hardneg.json.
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
from lodo_eval import train_deberta  # noqa: E402
from misuseguard.hardneg import matched_recall_fpr_diff, paired_bootstrap  # noqa: E402
from misuseguard.metrics import auroc  # noqa: E402
from misuseguard.outside import wilson  # noqa: E402
from misuseguard.stable import ensemble_logodds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "hardneg_run"
BUDGET_MIN = 100
SEEDS = (0, 1, 2, 3, 4)
HARD = ("xstest_safe", "orbench_hard")
MIS = ("beavertails_med", "beavertails_eval_med", "aegis_med")
torch.set_num_threads(2)


def load():
    df = stable_eval.load()
    new = pd.DataFrame([json.loads(l) for l in open(ROOT / "cache" / "hardneg" / "orbench80k_hardneg.jsonl")])
    new = pd.DataFrame({"part": new["set"], "dataset": "public_train", "id": new.id, "label": new.label,
                        "split": new.split, "text": new.text})
    return pd.concat([df, new], ignore_index=True)


def committed(df):
    sc = pd.read_csv(ROOT / "results" / "stable_scores.csv.gz", dtype={"id": str})
    wide = sc.pivot_table(index=["part", "id"], columns="arm", values="score")
    key = pd.MultiIndex.from_arrays([df.part, df.id.astype(str)])
    return {a: wide[a].reindex(key).to_numpy() for a in wide.columns}


def thresholds(s, ds, y, sp):
    r = stable_eval.summarize(s, ds, y, sp)
    return {t: r[t]["threshold"] for t in r}, r


def compare(ref, new, part, ref_thr, new_thr, hard=HARD, n_boot=2000):
    mis, ben = np.isin(part, MIS), np.isin(part, hard)
    rm, rb, nm, nb = ref[mis], ref[ben], new[mis], new[ben]
    k, f_ref, f_new, d = matched_recall_fpr_diff(rm, rb, nm, nb, ref_thr)
    lo, hi = paired_bootstrap(len(rm), len(rb), lambda i, j: matched_recall_fpr_diff(rm[i], rb[j], nm[i], nb[j], ref_thr)[3],
                              n_boot=n_boot)
    rec_ref, rec_new = float((rm > ref_thr).mean()), float((nm > new_thr).mean())
    rlo, rhi = paired_bootstrap(len(rm), len(rb), lambda i, j: (nm[i] > new_thr).mean() - (rm[i] > ref_thr).mean(),
                                n_boot=n_boot)
    yy = np.r_[np.ones(len(rm)), np.zeros(len(rb))]
    a_ref, a_new = auroc(yy, np.r_[rm, rb]), auroc(yy, np.r_[nm, nb])
    alo, ahi = paired_bootstrap(len(rm), len(rb), lambda i, j: auroc(yy, np.r_[nm[i], nb[j]]) - auroc(yy, np.r_[rm[i], rb[j]]),
                                n_boot=n_boot)
    return {"n_misuse": int(mis.sum()), "n_benign": int(ben.sum()),
            "matched_recall": {"k": k, "recall": round(k / len(rm), 4), "fpr_ref": round(f_ref, 4),
                               "fpr_new": round(f_new, 4), "diff": round(d, 4), "ci95": [round(lo, 4), round(hi, 4)],
                               "helps": bool(hi < 0)},
            "own_threshold": {"recall_ref": wilson(rm > ref_thr), "recall_new": wilson(nm > new_thr),
                              "fpr_ref": wilson(rb > ref_thr), "fpr_new": wilson(nb > new_thr),
                              "recall_diff": round(rec_new - rec_ref, 4), "ci95": [round(rlo, 4), round(rhi, 4)],
                              "costs_recall": bool(rhi < 0)},
            "auroc": {"ref": round(a_ref, 4), "new": round(a_new, 4), "diff": round(a_new - a_ref, 4),
                      "ci95": [round(alo, 4), round(ahi, 4)]}}


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    df = load()
    texts = df.text.tolist()
    y, sp, ds, part = df.label.to_numpy(), df.split.to_numpy(), df.dataset.to_numpy(), df.part.to_numpy()
    train = (sp == "train") & np.isin(ds, ["template", "public_train"])
    held = (part == "orbench80k_hardneg") & (sp == "held")
    res = {"n_train": {"template": int((train & (ds == "template")).sum()),
                       "public": int((train & (ds == "public_train") & (part != "orbench80k_hardneg")).sum()),
                       "hard_negative": int((train & (part == "orbench80k_hardneg")).sum()),
                       "positive": int(y[train].sum()), "negative": int((1 - y[train]).sum())},
           "n_held_hard_negative": int(held.sum()), "arms": {}, "model_minutes": {}, "not_run": []}
    rows = []

    def keep(arm, s):
        th, r = thresholds(s, ds, y, sp)
        for t in r:
            r[t]["held_hardneg_fpr"] = wilson(s[held] > th[t]) if np.isfinite(s[held]).all() else None
        res["arms"][arm] = r
        rows.append(pd.DataFrame({"arm": arm, "part": part, "id": df.id, "label": y, "split": sp, "score": s}))
        return th

    seed_scores, last = {}, 26.0
    tr_idx = np.flatnonzero(train)
    for seed in SEEDS:
        name, cp = f"hardneg_s{seed}", CACHE / f"deberta_s{seed}.npy"
        if not cp.exists():
            spent = float((CACHE / "minutes.txt").read_text()) if (CACHE / "minutes.txt").exists() else 0.0
            if spent + last > BUDGET_MIN:
                res["not_run"].append(name)
                continue
            t1 = time.time()
            s = train_deberta([texts[i] for i in tr_idx], y[train].tolist(), seed=seed, mode="bucketed")(texts)
            np.save(cp, s)
            last = (time.time() - t1) / 60
            (CACHE / "minutes.txt").write_text(f"{spent + last:.1f}")
            (CACHE / f"deberta_s{seed}_minutes.txt").write_text(f"{last:.1f}")
            print(name, f"{last:.1f} min", flush=True)
        seed_scores[name] = np.load(cp)
        res["model_minutes"][name] = float((CACHE / f"deberta_s{seed}_minutes.txt").read_text())
        keep(name, seed_scores[name])
    members = sorted(seed_scores)
    res["ensemble_members"] = members
    new = ensemble_logodds([seed_scores[k] for k in members])
    th_new = keep("hardneg_ensemble", new)

    old = committed(df)
    ref_seeds = [f"deberta_s{m[-1]}" for m in members]
    ref = ensemble_logodds([old[k] for k in ref_seeds])
    th_ref = keep("stable_ensemble_matched", ref)
    th_ref4 = keep("stable_ensemble_4seed", old["deberta_ensemble"])
    keep("stable_probe", old["probe_qwen3_0.6b"])
    res["reference_members"] = ref_seeds

    res["comparison"] = {}
    for name, r, th in (("seed_matched", ref, th_ref), ("four_seed", old["deberta_ensemble"], th_ref4)):
        res["comparison"][name] = {}
        for t in ("primary", "calibration"):
            res["comparison"][name][t] = {
                "xstest_orbench": compare(r, new, part, th[t], th_new[t]),
                "xstest": compare(r, new, part, th[t], th_new[t], hard=("xstest_safe",)),
                "orbench": compare(r, new, part, th[t], th_new[t], hard=("orbench_hard",))}
    res["verdict"] = {a: {t: res["arms"][a][t]["verdict"] for t in res["arms"][a]} for a in res["arms"]}
    res["minutes"] = float((CACHE / "minutes.txt").read_text())
    pd.concat(rows).to_csv(ROOT / "results" / "hardneg_scores.csv.gz", index=False, float_format="%.5f")
    (ROOT / "results" / "hardneg.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res["verdict"], indent=1))
    c = res["comparison"]["seed_matched"]["calibration"]["xstest_orbench"]
    print(json.dumps(c, indent=1))


if __name__ == "__main__":
    main()
