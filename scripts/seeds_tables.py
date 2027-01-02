"""Build results/seeds_tables.md from results/seeds.json."""
import json
from pathlib import Path

from stable_tables import LAB, bar_table

ROOT = Path(__file__).resolve().parents[1]
NAME = {"no_hardneg": "no hard negatives", "orbench80k": "OR-Bench-80k (pre-reg 7)",
        "loso_xstest": "XSTest held out (pre-reg 8)", "loso_orbench": "OR-Bench held out (pre-reg 8)"}
WHAT = {"H7-primary": "OR-Bench-80k vs none, FPR at matched recall, XSTest + OR-Bench",
        "H7-xstest": "OR-Bench-80k vs none, FPR at matched recall, XSTest",
        "H7-recall": "OR-Bench-80k vs none, recall at own threshold",
        "H8-transfer-orbench": "OR-Bench held out vs none, FPR at matched recall, OR-Bench",
        "H8-transfer-xstest": "XSTest held out vs none, FPR at matched recall, XSTest",
        "H8-more-sources": "XSTest held out vs OR-Bench-80k, FPR at matched recall, XSTest",
        "H8-recall-loso_xstest": "XSTest held out vs none, recall at own threshold",
        "H8-recall-loso_orbench": "OR-Bench held out vs none, recall at own threshold"}


def pts(x):
    return f"{100 * x:+.1f}"


def ci(c):
    return f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"


def seeds(m):
    return ",".join(map(str, m))


def main():
    R = json.loads((ROOT / "results" / "seeds.json").read_text())
    M = R["members"]["all_seeds"]
    L = ["# More seeds and seed-aware intervals (pre-registration 9)", "",
         "Differences in points, arm minus reference. 'items' is pre-registrations 7 and 8's paired bootstrap, models "
         "fixed. 'seeds + items' also resamples seeds within each arm and rebuilds the ensemble and its thresholds "
         "in each of 2,000 resamples. A reading is 'below zero' when the whole interval is below zero.", "",
         "## 1. Verdicts", "",
         "| Decision | Contrast | Threshold | Before (committed) | Two seeds, seeds + items | Reading | "
         "All seeds (arm; ref) | All seeds, difference | items | seeds + items | Reading |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, d in R["decisions"].items():
        name, t = key.split("/")
        b, a, z, m = d["before"], d["two_seeds"], d["all_seeds"], M[d["contrast"]]
        L.append(f"| {name} | {WHAT[name]} | {'template' if t == 'primary' else t} | {pts(b['diff'])} {ci(b['ci95'])} | "
                 f"{ci(a['ci95_seeds'])} | {a['reading_seeds']} | {seeds(m['new'])}; {seeds(m['ref'])} | "
                 f"{pts(z['diff'])} | {ci(z['ci95_items'])} | {ci(z['ci95_seeds'])} | {z['reading_seeds']} |")
    A = R["arms"]
    fin = {}
    for k in A:
        cfg, rest = k.split("/")
        arm, s = rest.rsplit("_", 1)
        if cfg == "all_seeds" and len(s.split("-")) >= len(fin.get(arm, "").split("-")):
            fin[arm] = s
    arms = [(f"{NAME[a]}, seeds {s.replace('-', ',')}", f"all_seeds/{a}_{s}") for a, s in fin.items()]
    n = 2
    for thr in ("primary", "calibration"):
        L += ["", f"## {n}. Ensembles with all finished seeds against the bar, "
              f"{'template' if thr == 'primary' else 'calibration'} threshold", ""]
        L += bar_table(A, arms, thr)
        n += 1
    L += ["", f"## {n}. Single seeds, calibration threshold", "",
          "| Model | " + " | ".join(LAB[d] for d in ("beavertails", "aegis", "xstest", "orbench")) + " |",
          "|---|---|---|---|---|"]
    for k, r in sorted(R["single_seed"].items(), key=lambda kv: (list(NAME).index(kv[0].rsplit("_s", 1)[0]), kv[0])):
        cal = r["calibration"]["sets"]
        L.append(f"| {k} | " + " | ".join(f"{100 * cal[d]['share']:.0f}%" for d in ("beavertails", "aegis", "xstest",
                                                                                   "orbench")) + " |")
    mm = ", ".join(f"{k} {v} wall, {R['model_cpu_minutes'][k]} CPU" for k, v in R["model_minutes"].items())
    L += ["", f"Compute: {R['minutes']} wall minutes and {R['cpu_minutes']} CPU minutes on 2 threads for training and "
          f"scoring ({mm or 'none'}). Not run, by the stopping rule: {', '.join(R['not_run']) or 'none'}.", ""]
    (ROOT / "results" / "seeds_tables.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
