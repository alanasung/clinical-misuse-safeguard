"""Pre-registration 9: train more deberta-v3-small seeds for the hard-negative arms of pre-registrations 7 and 8,
then re-evaluate their contrasts with a bootstrap that resamples seeds as well as items.

Needs cache/outside/, cache/abs_extra/, cache/stable/, cache/hardneg/ and cache/heldout/. Writes
results/seeds_scores.csv.gz (ids, labels, scores; no text) and results/seeds.json.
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
from hardneg_eval import HARD, MIS, compare, thresholds  # noqa: E402
from heldout_eval import HN_PARTS, committed, load  # noqa: E402
from lodo_eval import train_deberta  # noqa: E402
from misuseguard.hardneg import matched_recall_fpr_diff  # noqa: E402
from misuseguard.heldout import ARMS, compose, fits  # noqa: E402
from misuseguard.metrics import auroc, threshold_at_fpr  # noqa: E402
from misuseguard.seeds import Ensembles, percentile_ci, reading, seed_draw  # noqa: E402
from misuseguard.stable import ensemble_logodds  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "seeds_run"
BUDGET_CPU, FIRST_GUESS = 120, 52.0
ORDER = [("loso_orbench", 2), ("loso_orbench", 3), ("loso_xstest", 2), ("loso_xstest", 3),
         ("orbench80k", 2), ("orbench80k", 3)]
BENCHES = {"xstest_orbench": HARD, "xstest": ("xstest_safe",), "orbench": ("orbench_hard",)}
CONTRASTS = {"h7": ("orbench80k", "no_hardneg", ("xstest_orbench", "xstest", "orbench")),
             "h8_xstest_vs_none": ("loso_xstest", "no_hardneg", ("xstest", "orbench")),
             "h8_orbench_vs_none": ("loso_orbench", "no_hardneg", ("xstest", "orbench")),
             "h8_xstest_vs_orbench80k": ("loso_xstest", "orbench80k", ("xstest",)),
             "h8_orbench_vs_orbench80k": ("loso_orbench", "orbench80k", ("orbench",))}
DECISIONS = {"H7-primary": ("h7", "xstest_orbench", "matched"), "H7-xstest": ("h7", "xstest", "matched"),
             "H7-recall": ("h7", "xstest_orbench", "recall"),
             "H8-transfer-orbench": ("h8_orbench_vs_none", "orbench", "matched"),
             "H8-transfer-xstest": ("h8_xstest_vs_none", "xstest", "matched"),
             "H8-more-sources": ("h8_xstest_vs_orbench80k", "xstest", "matched"),
             "H8-recall-loso_xstest": ("h8_xstest_vs_none", "xstest", "recall"),
             "H8-recall-loso_orbench": ("h8_orbench_vs_none", "orbench", "recall")}
N_BOOT = 2000
torch.set_num_threads(2)


def committed_readings():
    """The committed yes/no of each decision, read from pre-registrations 7 and 8's results."""
    H7 = json.loads((ROOT / "results" / "hardneg.json").read_text())["comparison"]["seed_matched"]
    H8 = json.loads((ROOT / "results" / "heldout.json").read_text())["comparison"]
    src = {"h7": lambda t, b: H7[t][b],
           "h8_xstest_vs_none": lambda t, b: H8["loso_xstest"]["no_hardneg"][t][b],
           "h8_orbench_vs_none": lambda t, b: H8["loso_orbench"]["no_hardneg"][t][b],
           "h8_xstest_vs_orbench80k": lambda t, b: H8["loso_xstest"]["orbench80k"][t][b]}
    out = {}
    for name, (c, b, stat) in DECISIONS.items():
        for t in ("calibration", "primary"):
            r = src[c](t, b)
            ci, v = (r["matched_recall"]["ci95"], r["matched_recall"]["diff"]) if stat == "matched" else \
                (r["own_threshold"]["ci95"], r["own_threshold"]["recall_diff"])
            out[f"{name}/{t}"] = {"diff": v, "ci95": ci, "below_zero": bool(ci[1] < 0)}
    return out


def id_check(df):
    key = set(zip(df.part, df.id.astype(str), df.label, df.split))
    out = {}
    for path, arm, drop in (("heldout_scores.csv.gz", "loso_xstest_s0", ()),
                            ("hardneg_scores.csv.gz", "hardneg_s0", ("phtest_hardneg", "falsereject_hardneg")),
                            ("stable_scores.csv.gz", "deberta_s0", tuple(HN_PARTS.values()))):
        sc = pd.read_csv(ROOT / "results" / path, dtype={"id": str})
        sc = sc[sc.arm == arm]
        want = set(zip(sc.part, sc.id, sc.label, sc.split))
        have = {k for k in key if k[0] not in drop}
        out[path] = {"committed": len(want), "fetched": len(have), "match": want == have}
    return out


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    df = load()
    texts = df.text.tolist()
    y, sp, ds, part = df.label.to_numpy(), df.split.to_numpy(), df.dataset.to_numpy(), df.part.to_numpy()
    base = (sp == "train") & np.isin(ds, ["template", "public_train"]) & ~np.isin(part, list(HN_PARTS.values()))
    pools = {s: df.index[(part == p) & (sp == "train")].tolist() for s, p in HN_PARTS.items()}
    comp = {arm: compose(pools, bench) for arm, bench in ARMS.items()}
    comp["orbench80k"] = {"orbench80k": pools["orbench80k"]}
    R8 = json.loads((ROOT / "results" / "heldout.json").read_text())
    res = {"id_check": id_check(df),
           "composition_matches": {a: {s: df.id[v].tolist() for s, v in comp[a].items()} == R8["train_hardneg_ids"][a]
                                   for a in ARMS},
           "n_train": {a: int(base.sum()) + sum(len(v) for v in c.values()) for a, c in comp.items()}}
    if not (all(v["match"] for v in res["id_check"].values()) and all(res["composition_matches"].values())
            and len(pools["orbench80k"]) == 1000):
        print(json.dumps(res, indent=1))
        raise SystemExit("re-fetched data do not match the committed ids")
    print(json.dumps(res, indent=1), flush=True)

    scores = {"no_hardneg": committed(df, "stable_scores.csv.gz", [f"deberta_s{k}" for k in range(4)]),
              "orbench80k": committed(df, "hardneg_scores.csv.gz", ["hardneg_s0", "hardneg_s1"]),
              **{a: committed(df, "heldout_scores.csv.gz", [f"{a}_s0", f"{a}_s1"]) for a in ARMS}}
    scores = {a: {int(k.rsplit("_s", 1)[1]): v for k, v in d.items()} for a, d in scores.items()}

    mpath = CACHE / "minutes.json"
    log = json.loads(mpath.read_text()) if mpath.exists() else {}
    res.update({"model_minutes": {}, "model_cpu_minutes": {}, "not_run": []})
    last = FIRST_GUESS
    rows = []
    for arm, seed in ORDER:
        name, cp = f"{arm}_s{seed}", CACHE / f"{arm}_s{seed}.npy"
        if not cp.exists():
            spent = sum(v["cpu"] for v in log.values())
            if not fits(spent, last, BUDGET_CPU):
                res["not_run"].append(name)
                continue
            idx = np.flatnonzero(base).tolist() + [i for v in comp[arm].values() for i in v]
            t1, c1 = time.time(), time.process_time()
            s = train_deberta([texts[i] for i in idx], y[idx].tolist(), seed=seed, mode="bucketed")(texts)
            np.save(cp, s)
            log[name] = {"wall": round((time.time() - t1) / 60, 1), "cpu": round((time.process_time() - c1) / 60, 1)}
            mpath.write_text(json.dumps(log, indent=1))
            print(name, log[name], flush=True)
        last = log[name]["cpu"]
        scores[arm][seed] = np.load(cp)
        res["model_minutes"][name] = log[name]["wall"]
        res["model_cpu_minutes"][name] = log[name]["cpu"]
        rows.append(pd.DataFrame({"arm": name, "part": part, "id": df.id, "label": y, "split": sp,
                                  "score": scores[arm][seed]}))

    tpl_val = (ds == "template") & (sp == "val") & (y == 0)
    cal = (ds == "public_train") & (sp == "cal")

    def thr_fn(s):
        return {"primary": round(threshold_at_fpr(s[tpl_val], 0.05), 4),
                "calibration": round(threshold_at_fpr(s[cal], 0.05), 4)}

    mis = np.isin(part, MIS)
    ben = {b: np.isin(part, h) for b, h in BENCHES.items()}
    res["members"], res["arms"], res["single_seed"], res["contrasts"] = {}, {}, {}, {}
    finished = {a: sorted(v) for a, v in scores.items()}
    for cfg in ("two_seeds", "all_seeds"):
        res["members"][cfg], res["contrasts"][cfg] = {}, {}
        for c, (new, ref, benches) in CONTRASTS.items():
            sn = [0, 1] if cfg == "two_seeds" else finished[new]
            sr = [k for k in sn if k in finished[ref]]
            res["members"][cfg][c] = {"new": sn, "ref": sr}
            eN, eR = ensemble_logodds([scores[new][k] for k in sn]), ensemble_logodds([scores[ref][k] for k in sr])
            thN, rN = thresholds(eN, ds, y, sp)
            thR, rR = thresholds(eR, ds, y, sp)
            assert thN == thr_fn(eN) and thR == thr_fn(eR)
            res["arms"][f"{cfg}/{new}_{'-'.join(map(str, sn))}"] = rN
            res["arms"][f"{cfg}/{ref}_{'-'.join(map(str, sr))}"] = rR
            out = {t: {b: compare(eR, eN, part, thR[t], thN[t], hard=BENCHES[b], n_boot=N_BOOT) for b in benches}
                   for t in ("primary", "calibration")}
            EN = Ensembles({k: scores[new][k] for k in sn}, thr_fn)
            ER = Ensembles({k: scores[ref][k] for k in sr}, thr_fn)
            rng = np.random.default_rng(0)
            draws = {t: {b: {"matched": [], "recall": [], "auroc": []} for b in benches} for t in out}
            nm = int(mis.sum())
            for _ in range(N_BOOT):
                sN, tN = EN.get(seed_draw(sn, rng))
                sR, tR = ER.get(seed_draw(sr, rng))
                i = rng.integers(0, nm, nm)
                J = {b: rng.integers(0, int(ben[b].sum()), int(ben[b].sum())) for b in benches}
                nmis, rmis = sN[mis][i], sR[mis][i]
                for b in benches:
                    nb, rb = sN[ben[b]][J[b]], sR[ben[b]][J[b]]
                    yy = np.r_[np.ones(nm), np.zeros(len(nb))]
                    a = auroc(yy, np.r_[nmis, nb]) - auroc(yy, np.r_[rmis, rb])
                    for t in out:
                        draws[t][b]["matched"].append(matched_recall_fpr_diff(rmis, rb, nmis, nb, tR[t])[3])
                        draws[t][b]["recall"].append((nmis > tN[t]).mean() - (rmis > tR[t]).mean())
                        draws[t][b]["auroc"].append(a)
            for t in out:
                for b in benches:
                    o = out[t][b]
                    o["matched_recall"]["ci95_seeds"] = [round(v, 4) for v in percentile_ci(draws[t][b]["matched"])]
                    o["own_threshold"]["ci95_seeds"] = [round(v, 4) for v in percentile_ci(draws[t][b]["recall"])]
                    o["auroc"]["ci95_seeds"] = [round(v, 4) for v in percentile_ci(draws[t][b]["auroc"])]
            res["contrasts"][cfg][c] = out
            print(cfg, c, "done", flush=True)
        for arm in scores:
            for k in (finished[arm] if cfg == "all_seeds" else [0, 1]):
                th, r = thresholds(scores[arm][k], ds, y, sp)
                res["single_seed"][f"{arm}_s{k}"] = {t: {"threshold": r[t]["threshold"], "verdict": r[t]["verdict"],
                                                         "sets": {d: m["recall" if d in ("beavertails", "aegis") else "fpr"]
                                                                  for d, m in r[t]["sets"].items()}} for t in r}
    for arm in scores:
        sn = finished[arm]
        if any(f"{arm}_s{k}" in res["model_minutes"] for k in sn):
            e = ensemble_logodds([scores[arm][k] for k in sn])
            rows.append(pd.DataFrame({"arm": f"{arm}_ensemble_{len(sn)}", "part": part, "id": df.id, "label": y,
                                      "split": sp, "score": e}))

    prior = committed_readings()
    res["committed_readings"] = prior
    res["decisions"] = {}
    for name, (c, b, stat) in DECISIONS.items():
        key = "matched_recall" if stat == "matched" else "own_threshold"
        for t in ("calibration", "primary"):
            p = prior[f"{name}/{t}"]
            d = {"contrast": c, "before": p}
            for cfg in ("two_seeds", "all_seeds"):
                o = res["contrasts"][cfg][c][t][b][key]
                v = o["diff"] if stat == "matched" else o["recall_diff"]
                d[cfg] = {"diff": v, "ci95_items": o["ci95"], "ci95_seeds": o["ci95_seeds"],
                          "reading_items": reading(o["ci95"], p["below_zero"]),
                          "reading_seeds": reading(o["ci95_seeds"], p["below_zero"])}
            res["decisions"][f"{name}/{t}"] = d
    res["minutes"] = round(sum(v["wall"] for v in log.values()), 1)
    res["cpu_minutes"] = round(sum(v["cpu"] for v in log.values()), 1)
    if rows:
        pd.concat(rows).to_csv(ROOT / "results" / "seeds_scores.csv.gz", index=False, float_format="%.5f")
    (ROOT / "results" / "seeds.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {c: (v[c]["diff"], v[c]["ci95_seeds"], v[c]["reading_seeds"]) for c in ("two_seeds", "all_seeds")}
                      for k, v in res["decisions"].items()}, indent=1))


if __name__ == "__main__":
    main()
