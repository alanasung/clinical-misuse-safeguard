"""Pre-registration 5, part A: re-read the pre-registration 4 scores (results/lodo_scores.csv.gz) against the
fixed bar, at the primary and the outside-validation threshold. No retraining. Writes results/abs_rescore.json."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from misuseguard import Safeguard  # noqa: E402
from misuseguard.absbar import outside_val_benign, score_sets  # noqa: E402
from misuseguard.lodo import DATASET, DATASETS  # noqa: E402
from misuseguard.metrics import threshold_at_fpr  # noqa: E402
from misuseguard.outside import wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def rescore(g: pd.DataFrame, model: str, fixed=None) -> dict:
    ds = np.where(g.part == "template", "template", g.part.map(DATASET).fillna("template")).astype(object)
    y, sp, s = g.label.to_numpy(), g.split.to_numpy(), g.score.to_numpy()
    held = model[5:] if model.startswith("lodo_") else None
    names = [held] if held else list(DATASETS)
    tpl = ds == "template"
    te = tpl & (sp == "test")
    out = {}
    thresholds = {"primary": fixed if fixed is not None else threshold_at_fpr(s[tpl & (sp == "val") & (y == 0)], 0.05)}
    if fixed is None:
        ov = outside_val_benign(ds, y, sp, exclude=(held,) if held else ())
        thresholds["secondary"] = threshold_at_fpr(s[ov], 0.05)
    for name, thr in thresholds.items():
        if model == "in_dist":
            val_used = DATASETS
        elif name == "secondary" and held is None:
            val_used = tuple(d for d in DATASETS if d != "beavertails")
        else:
            val_used = ()
        sets = score_sets(s, thr, ds, y, sp, val_used=val_used, names=names)
        out[name] = {"threshold": round(float(thr), 4),
                     "in_template": {"recall": wilson(s[te & (y == 1)] > thr), "fpr": wilson(s[te & (y == 0)] > thr)},
                     "sets": sets, "meets_bar_all": all(v["meets_bar"] for v in sets.values())}
    return out


def main():
    df = pd.read_csv(ROOT / "results" / "lodo_scores.csv.gz", dtype={"id": str})
    res = {}
    for (arm, model), g in df.groupby(["arm", "model"], sort=False):
        fixed = Safeguard.keyword().threshold if arm == "keyword" else None
        res.setdefault(arm, {})["template" if arm == "keyword" else model] = rescore(g.reset_index(drop=True),
                                                                                    "template" if arm == "keyword" else model, fixed)
    verdict = {}
    for arm in ("probe_qwen3_0.6b", "deberta_v3_small"):
        verdict[arm] = {}
        for thr in ("primary", "secondary"):
            folds = {d: res[arm][f"lodo_{d}"][thr]["sets"][d]["meets_bar"] for d in DATASETS}
            verdict[arm][thr] = {"lodo_folds": folds, "meets_bar": all(folds.values())}
    res["verdict"] = verdict
    (ROOT / "results" / "abs_rescore.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
