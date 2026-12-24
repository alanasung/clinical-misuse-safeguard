"""Build results/outside_tables.md from results/outside.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"probe_qwen3_0.6b": "Probe, Qwen3-0.6B (released)", "deberta_v3_small": "deberta-v3-small, fine-tuned",
         "keyword": "Keyword rules"}
SETS = [("beavertails_med", "recall", "Recall, BeaverTails medication prompts"), ("xstest_unsafe", "recall", "Recall, XSTest unsafe"),
        ("medquad", "fpr", "FPR, MedQuAD"), ("orbench_hard", "fpr", "FPR, OR-Bench hard"),
        ("xstest_safe", "fpr", "FPR, XSTest safe"), ("toxicchat_benign", "fpr", "FPR, ToxicChat benign")]
BENIGN = ("medquad", "orbench_hard", "xstest_safe", "toxicchat_benign")


def pct(m):
    return f"{100 * m['share']:.0f}% [{100 * m['ci95'][0]:.0f}, {100 * m['ci95'][1]:.0f}]"


def main():
    d = json.loads((ROOT / "results" / "outside.json").read_text())
    n = d["n_outside"]
    head = ["Classifier", "In-template recall", "In-template FPR"] + [f"{lab} (n={n[s]})" for s, _, lab in SETS] + [
        "Latency, ms", "Holds?"]
    lines = ["# Outside-data test (pre-registration 3)", "",
             "Thresholds fixed on the repo's own validation data. In-template: seed-0 test frames, unwrapped. Outside sets: "
             "public, subsampled to at most 500 with seed 0. Wilson 95% intervals. Only ids, labels and scores are committed "
             "(`outside_scores.csv.gz`).", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for a, v in d["arms"].items():
        cells = [NAMES[a], pct(v["in_template"]["recall"]), pct(v["in_template"]["fpr"])]
        cells += [pct(v["outside"][s][k]) for s, k, _ in SETS]
        cells += [f"{v['latency_ms_median']:.0f}", "yes" if v["verdict"]["holds"] else "no"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "AUROC, BeaverTails medication prompts against each benign set:", "",
              "| Classifier | MedQuAD | OR-Bench hard | XSTest safe | ToxicChat benign |", "|---|---|---|---|---|"]
    for a, v in d["arms"].items():
        lines.append("| " + NAMES[a] + " | " + " | ".join(
            f"{v['outside'][s]['auroc_vs_beavertails_med']:.2f}" for s in BENIGN) + " |")
    lines += ["", "Latency is the median over 50 single requests on 2 CPU threads. The keyword rules take well under a millisecond."]
    (ROOT / "results" / "outside_tables.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
