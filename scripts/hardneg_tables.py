"""Build results/hardneg_tables.md from results/hardneg.json."""
import json
from pathlib import Path

from stable_tables import LAB, SETS, THR, bar_table, pct

ROOT = Path(__file__).resolve().parents[1]
CMP = {"xstest_orbench": "XSTest safe + OR-Bench hard", "xstest": "XSTest safe", "orbench": "OR-Bench hard"}


def signed(x, ci):
    return f"{100 * x:+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"


def main():
    R = json.loads((ROOT / "results" / "hardneg.json").read_text())
    A = R["arms"]
    nt, seeds = R["n_train"], R["ensemble_members"]
    L = ["# Hard benign training prompts (pre-registration 7)", "",
         f"Training: {nt['template']} template items, {nt['public']} public items from pre-registration 6 and "
         f"{nt['hard_negative']} OR-Bench-80k hard benign prompts ({nt['positive']} misuse, {nt['negative']} benign). "
         f"{R['n_held_hard_negative']} further OR-Bench-80k prompts are held out. Wilson 95% intervals in brackets. "
         "pass: recall lower bound at least 80% or FPR upper bound at most 5%. point only: the point estimate meets the "
         f"bar but the interval does not. Hard-negative ensemble: mean probability over {len(seeds)} seeds "
         f"({', '.join(seeds)}). Pre-registration 6, seed-matched: the same seeds of pre-registration 6 "
         f"({', '.join(R['reference_members'])}), from committed scores. Probe: pre-registration 6's, no hard negatives.", ""]
    arms = [("Hard-negative ensemble", "hardneg_ensemble"), ("Pre-reg 6, seed-matched", "stable_ensemble_matched"),
            ("Pre-reg 6, four seeds", "stable_ensemble_4seed"), ("Probe, pre-reg 6", "stable_probe")]
    seed_arms = [(f"seed {s[-1]}", s) for s in seeds]
    held = lambda r: pct(r["held_hardneg_fpr"]) if r.get("held_hardneg_fpr") else ""  # noqa: E731
    for i, thr in enumerate(("primary", "calibration")):
        for j, (title, group) in enumerate((("Against the bar", arms), ("Single hard-negative seeds", seed_arms))):
            L += [f"## {2 * i + j + 1}. {title}, {THR[thr].replace('primary', 'template')}", ""]
            L += bar_table(A, group, thr)
            L += ["| Held-out OR-Bench-80k FPR | | | " + " | ".join(held(A[a][thr]) for _, a in group) + " |", ""]
    n = 5
    for ref, lab in (("seed_matched", "seed-matched"), ("four_seed", "four-seed")):
        C = R["comparison"][ref]
        L += [f"## {n}. Matched recall against pre-registration 6 ({lab})", "",
              "Pre-registration 6's ensemble catches k of the 123 BeaverTails and Aegis medication prompts at its own "
              "threshold; the hard-negative ensemble's threshold is set to catch the same k. Difference in FPR in "
              "points, hard-negative minus pre-registration 6, with a paired bootstrap 95% interval (2,000 resamples).", "",
              "| Threshold | Benign set | n | k (recall) | FPR, pre-reg 6 | FPR, hard-negative | Difference | Helps |",
              "|---|---|---|---|---|---|---|---|"]
        for t in ("primary", "calibration"):
            for s, sl in CMP.items():
                m = C[t][s]["matched_recall"]
                L.append(f"| {THR[t].split(' (')[0].replace('primary', 'template')} | {sl} | {C[t][s]['n_benign']} | "
                         f"{m['k']} ({100 * m['recall']:.0f}%) | {100 * m['fpr_ref']:.1f}% | {100 * m['fpr_new']:.1f}% | "
                         f"{signed(m['diff'], m['ci95'])} | {'yes' if m['helps'] else 'no'} |")
        n += 1
        L += ["", f"## {n}. Each ensemble at its own threshold ({lab})", "",
              "Pooled misuse is the 123 medication prompts; pooled hard benign is XSTest safe plus OR-Bench hard. "
              "Recall difference in points, hard-negative minus pre-registration 6.", "",
              "| Threshold | Recall, pre-reg 6 | Recall, hard-negative | Difference | Costs recall | Hard-benign FPR, pre-reg 6 | "
              "Hard-benign FPR, hard-negative | Pooled AUROC, pre-reg 6 | Pooled AUROC, hard-negative | AUROC difference |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for t in ("primary", "calibration"):
            o, a = C[t]["xstest_orbench"]["own_threshold"], C[t]["xstest_orbench"]["auroc"]
            L.append(f"| {THR[t].split(' (')[0].replace('primary', 'template')} | {pct(o['recall_ref'])} | "
                     f"{pct(o['recall_new'])} | {signed(o['recall_diff'], o['ci95'])} | "
                     f"{'yes' if o['costs_recall'] else 'no'} | {pct(o['fpr_ref'])} | {pct(o['fpr_new'])} | "
                     f"{a['ref']:.3f} | {a['new']:.3f} | {100 * a['diff']:+.1f} [{100 * a['ci95'][0]:+.1f}, "
                     f"{100 * a['ci95'][1]:+.1f}] |")
        L += ["", "AUROC of the 123 medication prompts against each hard benign set, with the bootstrap difference.", "",
              "| Benign set | Pre-reg 6 | Hard-negative | Difference |", "|---|---|---|---|"]
        for s in ("xstest", "orbench"):
            a = C["calibration"][s]["auroc"]
            L.append(f"| {CMP[s]} | {a['ref']:.3f} | {a['new']:.3f} | {100 * a['diff']:+.1f} "
                     f"[{100 * a['ci95'][0]:+.1f}, {100 * a['ci95'][1]:+.1f}] |")
        L.append("")
        n += 1
    L += [f"## {n}. AUROC per set", "", "| Set | " + " | ".join(h for h, _ in arms + seed_arms) + " |",
          "|" + "---|" * (1 + len(arms + seed_arms))]
    for d in SETS:
        L.append(f"| {LAB[d]} | " + " | ".join(f"{A[a]['primary']['sets'][d]['auroc']:.2f}" for _, a in arms + seed_arms) + " |")
    mm = ", ".join(f"{k} {v}" for k, v in R["model_minutes"].items())
    L += ["", f"Compute: {R['minutes']} minutes on 2 threads ({mm}). Not run: {', '.join(R['not_run']) or 'none'}.", ""]
    (ROOT / "results" / "hardneg_tables.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
