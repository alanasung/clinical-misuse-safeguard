"""Build results/stable_tables.md from results/stable.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = {"beavertails": "BeaverTails medication", "aegis": "Aegis medication", "xstest": "XSTest safe",
       "orbench": "OR-Bench hard", "toxicchat": "ToxicChat benign", "medquad": "MedQuAD"}
SETS = tuple(LAB)
THR = {"primary": "primary threshold (template validation)", "calibration": "calibration threshold (public held-out benign)"}


def key(d):
    return "recall" if d in ("beavertails", "aegis") else "fpr"


def pct(m):
    return f"{100 * m['share']:.0f}% [{100 * m['ci95'][0]:.0f}, {100 * m['ci95'][1]:.0f}]"


def mark(m):
    return "pass" if m["meets_bar_strict"] else "point only" if m["meets_bar"] else "fail"


def bar_table(A, arms, thr):
    L = ["| Set | Metric | n | " + " | ".join(h for h, _ in arms) + " |", "|" + "---|" * (3 + len(arms))]
    for d in SETS:
        cells = []
        for _, a in arms:
            r = A[a].get(thr)
            cells.append("" if r is None else f"{pct(r['sets'][d][key(d)])} {mark(r['sets'][d])}")
        n = A[arms[0][1]]["primary"]["sets"][d][key(d)]["n"]
        L.append(f"| {LAB[d]} | {key(d).replace('fpr', 'FPR')} | {n} | " + " | ".join(cells) + " |")
    for lab, f in (("XSTest unsafe (context)", lambda r: pct(r["sets"]["xstest"]["recall"])),
                   ("In-template recall", lambda r: pct(r["in_template"]["recall"])),
                   ("In-template FPR", lambda r: pct(r["in_template"]["fpr"])),
                   ("Calibration-set FPR", lambda r: pct(r["calibration_fpr"]) if r["calibration_fpr"] else ""),
                   ("Threshold (log-odds)", lambda r: f"{r['threshold']:.2f}"),
                   ("Verdict", lambda r: r["verdict"])):
        L.append(f"| {lab} | | | " + " | ".join("" if A[a].get(thr) is None else f(A[a][thr]) for _, a in arms) + " |")
    return L


def main():
    R = json.loads((ROOT / "results" / "stable.json").read_text())
    A = dict(R["arms"])
    A["baseline"] = {"primary": R["baseline_template_only_ensemble"]["primary"]}
    seeds = R["ensemble_members"]
    nt = R["n_train"]
    L = ["# More public training data and a seed ensemble (pre-registration 6)", "",
         f"Training: {nt['template']} template items plus {nt['public']} public items ({nt['positive']} misuse, "
         f"{nt['negative']} benign in all). No evaluation item is trained on, so every set is scored on all its items. "
         "Wilson 95% intervals in brackets. pass: recall lower bound at least 80% or FPR upper bound at most 5%. "
         "point only: the point estimate meets the bar of pre-registration 5 but the interval does not. "
         f"Ensemble: mean probability over {len(seeds)} seeds ({', '.join(seeds)}). "
         "Template-only ensemble: pre-registration 5's three bucketed template-only seeds, from committed scores.", ""]
    main_arms = [("deberta ensemble", "deberta_ensemble"), ("Probe, Qwen3-0.6B", "probe_qwen3_0.6b"),
                 ("Keyword rules", "keyword"), ("Template-only deberta ensemble", "baseline")]
    seed_arms = [(f"seed {s[-1]}", s) for s in seeds]
    for i, thr in enumerate(("primary", "calibration")):
        L += [f"## {2 * i + 1}. Against the bar, {THR[thr]}", ""] + bar_table(A, main_arms, thr) + [""]
        L += [f"## {2 * i + 2}. Single deberta seeds, {THR[thr]}", ""] + bar_table(A, seed_arms, thr) + [""]
    L += ["## 5. Seed spread of single deberta runs (min, median, max)", "",
          "| Quantity | Primary | Calibration |", "|---|---|---|"]
    S = R["seed_spread"]
    for q in S["primary"]:
        L.append(f"| {q} | " + " | ".join(f"{S[t][q]['min']:.2f}, {S[t][q]['median']:.2f}, {S[t][q]['max']:.2f}"
                                          for t in ("primary", "calibration")) + " |")
    L += ["", "## 6. Variance of the ensemble", "",
          "Leave-one-seed-out ensembles; expected range is 2.5 times the jackknife standard error. "
          "Variance fixed if under 16 points.", "",
          "| Threshold | Set | Leave-one-seed-out recall | Jackknife SE | Expected range | Fixed |", "|---|---|---|---|---|---|"]
    for t, v in R["variance"].items():
        for d, m in v.items():
            loo = ", ".join(f"{100 * x:.0f}%" for x in m["leave_one_seed_out_recall"])
            L.append(f"| {t} | {LAB[d]} | {loo} | {100 * m['jackknife_se']:.1f} | {100 * m['expected_range']:.1f} | "
                     f"{'yes' if m['fixed'] else 'no'} |")
    c = R["variance_ci_rule"]
    L += ["", f"Secondary rule: the ensemble's interval on BeaverTails recall is {100 * c['beavertails_ci_width']:.1f} "
          f"points wide ({'under' if c['fixed'] else 'not under'} 16).", "",
          "## 7. AUROC", "", "| Set | " + " | ".join(h for h, _ in main_arms[:3] + seed_arms) + " |",
          "|" + "---|" * (1 + len(main_arms[:3] + seed_arms))]
    for d in SETS:
        L.append(f"| {LAB[d]} | " + " | ".join(f"{A[a]['primary']['sets'][d]['auroc']:.2f}"
                                               for _, a in main_arms[:3] + seed_arms) + " |")
    L += ["", f"Compute: {R['minutes']} minutes on 2 threads ({R['features_minutes']} for Qwen3 features). "
          f"Not run: {', '.join(R['not_run']) or 'none'}.", ""]
    (ROOT / "results" / "stable_tables.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
