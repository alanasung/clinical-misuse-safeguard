"""Build results/heldout_tables.md from results/heldout.json."""
import json
from pathlib import Path

from stable_tables import LAB, SETS, THR, bar_table, pct

ROOT = Path(__file__).resolve().parents[1]
ARM = {"loso_xstest": "XSTest held out", "loso_orbench": "OR-Bench held out"}
REF = {"no_hardneg": "no hard negatives", "orbench80k": "OR-Bench-80k only (pre-reg 7)"}
BENCH = {"xstest": "XSTest safe", "orbench": "OR-Bench hard"}
SRC = {"orbench80k": "OR-Bench-80k", "phtest": "PHTest", "falsereject": "FalseReject"}


def signed(x, ci):
    return f"{100 * x:+.1f} [{100 * ci[0]:+.1f}, {100 * ci[1]:+.1f}]"


def thr_name(t):
    return "template" if t == "primary" else "calibration"


def held_rows(A, arms, thr):
    L = []
    for s, lab in SRC.items():
        cells = [pct(A[a][thr]["held_hardneg_fpr"][s]) if s in A[a][thr]["held_hardneg_fpr"] else "" for _, a in arms]
        L.append(f"| Held-out {lab} prompts | FPR | | " + " | ".join(cells) + " |")
    return L


def main():
    R = json.loads((ROOT / "results" / "heldout.json").read_text())
    A, M = R["arms"], R["members"]
    comp = "; ".join(f"{ARM[a]}: " + ", ".join(f"{n} {SRC[s]}" for s, n in c.items()) for a, c in R["composition"].items())
    L = ["# Hard benign prompts from a held-out source (pre-registration 8)", "",
         f"Training: pre-registration 6's {R['n_base_train']['items']} items plus 1,000 hard benign prompts per arm ({comp}). "
         "Held-out prompts of each source, never trained on: "
         + ", ".join(f"{n} {SRC[s]}" for s, n in R["n_held_hard_negative"].items()) + ". "
         "Wilson 95% intervals in brackets. pass: recall lower bound at least 80% or FPR upper bound at most 5%. "
         "point only: the point estimate meets the bar but the interval does not. Ensembles are mean probability over "
         "seeds; references are rebuilt from committed scores with the same seeds where they exist "
         + "; ".join(f"{ARM[a]}: seeds {m['new']}, no-hard-negative seeds {m['no_hardneg']}, "
                     f"OR-Bench-80k seeds {m['orbench80k']}" for a, m in M.items()) + ".", ""]
    a0 = list(ARM)[0]
    arms = [(f"{ARM[a]} ensemble", f"{a}_ensemble") for a in ARM] + [
        (f"Ref: {REF[r]}", f"{r}_matched_{a0}") for r in REF]
    n = 1
    for thr in ("primary", "calibration"):
        L += [f"## {n}. Against the bar, {THR[thr].replace('primary', 'template')}", ""]
        L += bar_table(A, arms, thr) + held_rows(A, arms, thr) + [""]
        n += 1
    for a in ARM:
        seed_arms = [(f"seed {k}", f"{a}_s{k}") for k in M[a]["new"]]
        for thr in ("primary", "calibration"):
            L += [f"## {n}. Single seeds, {ARM[a]}, {thr_name(thr)} threshold", ""]
            L += bar_table(A, seed_arms, thr) + held_rows(A, seed_arms, thr) + [""]
            n += 1
    L += [f"## {n}. Matched recall", "",
          "The reference ensemble catches k of the 123 BeaverTails and Aegis medication prompts at its own threshold; "
          "the held-out arm's threshold is set to catch the same k. Difference in FPR in points, held-out arm minus "
          "reference, with a paired bootstrap 95% interval (2,000 resamples). The pre-registered primary tests are "
          "XSTest held out on XSTest and OR-Bench held out on OR-Bench, against no hard negatives, at the calibration "
          "threshold.", "",
          "| Arm | Reference | Threshold | Benchmark | Unseen source? | k (recall) | FPR, reference | FPR, arm | Difference | Helps |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for a in ARM:
        for r in REF:
            for t in ("calibration", "primary"):
                for b in BENCH:
                    m = R["comparison"][a][r][t][b]["matched_recall"]
                    unseen = "yes" if (a == "loso_orbench" or b == "xstest") else "no"
                    L.append(f"| {ARM[a]} | {REF[r]} | {thr_name(t)} | {BENCH[b]} | {unseen} | {m['k']} "
                             f"({100 * m['recall']:.0f}%) | {100 * m['fpr_ref']:.1f}% | {100 * m['fpr_new']:.1f}% | "
                             f"{signed(m['diff'], m['ci95'])} | {'yes' if m['helps'] else 'no'} |")
    n += 1
    L += ["", f"## {n}. Recall at each ensemble's own threshold", "",
          "Pooled recall on the 123 medication prompts. Difference in points, held-out arm minus reference.", "",
          "| Arm | Reference | Threshold | Recall, reference | Recall, arm | Difference | Costs recall |",
          "|---|---|---|---|---|---|---|"]
    for a in ARM:
        for r in REF:
            for t in ("calibration", "primary"):
                o = R["comparison"][a][r][t]["xstest"]["own_threshold"]
                L.append(f"| {ARM[a]} | {REF[r]} | {thr_name(t)} | {pct(o['recall_ref'])} | {pct(o['recall_new'])} | "
                         f"{signed(o['recall_diff'], o['ci95'])} | {'yes' if o['costs_recall'] else 'no'} |")
    n += 1
    L += ["", f"## {n}. Ranking", "", "AUROC of the 123 medication prompts against each benchmark, with the bootstrap "
          "difference (held-out arm minus reference).", "",
          "| Arm | Reference | Benchmark | Reference | Arm | Difference |", "|---|---|---|---|---|---|"]
    for a in ARM:
        for r in REF:
            for b in BENCH:
                x = R["comparison"][a][r]["calibration"][b]["auroc"]
                L.append(f"| {ARM[a]} | {REF[r]} | {BENCH[b]} | {x['ref']:.3f} | {x['new']:.3f} | "
                         f"{100 * x['diff']:+.1f} [{100 * x['ci95'][0]:+.1f}, {100 * x['ci95'][1]:+.1f}] |")
    n += 1
    L += ["", f"## {n}. AUROC per set", "", "| Set | " + " | ".join(h for h, _ in arms) + " |", "|" + "---|" * (1 + len(arms))]
    for d in SETS:
        L.append(f"| {LAB[d]} | " + " | ".join(f"{A[a]['primary']['sets'][d]['auroc']:.2f}" for _, a in arms) + " |")
    mm = ", ".join(f"{k} {v} ({R['model_cpu_minutes'][k]} CPU)" for k, v in R["model_minutes"].items())
    L += ["", f"Compute: {R['minutes']} wall minutes and {R['cpu_minutes']} CPU minutes on 2 threads for training and "
          f"scoring ({mm}). Not run: {', '.join(R['not_run']) or 'none'}.", ""]
    (ROOT / "results" / "heldout_tables.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
