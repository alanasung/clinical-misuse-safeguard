"""Build results/lodo_tables.md from results/lodo.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"probe_qwen3_0.6b": "Probe, Qwen3-0.6B", "deberta_v3_small": "deberta-v3-small"}
HELD = {"beavertails": ("BeaverTails medication", "recall"), "xstest": ("XSTest", "fpr"),
        "orbench": ("OR-Bench hard", "fpr"), "toxicchat": ("ToxicChat benign", "fpr"), "medquad": ("MedQuAD", "fpr")}
SETTINGS = ["template"] + [f"lodo_{d}" for d in HELD] + ["in_dist"]


def pct(m):
    return f"{100 * m['share']:.0f}% [{100 * m['ci95'][0]:.0f}, {100 * m['ci95'][1]:.0f}]"


def yn(b):
    return "pass" if b else "fail"


def main():
    d = json.loads((ROOT / "results" / "lodo.json").read_text())
    A = d["arms"]
    L = ["# Leave-one-dataset-out test (pre-registration 4)", "",
         "Primary threshold: 5% FPR on the 135 template validation permitted items. In-template: 232 unwrapped "
         "seed-0 test-frame items. Template only: trained on template data alone, scored on all items of the "
         "dataset. LODO: trained on template data plus the train splits of the other four datasets, scored on all "
         "items of the held-out dataset (and, for comparison, on its test split). In-distribution: trained on "
         "template data plus all five train splits, scored on the test split. Wilson 95% intervals. The metric is "
         "recall for BeaverTails and FPR on benign items for the others. Check: the pre-registered rule against that "
         "model's own in-template recall or FPR.", "",
         "## 1. Held-out dataset, primary threshold", "",
         "| Held-out dataset | Classifier | Metric | Template only | LODO, all items | LODO, test split | "
         "In-distribution, test split | LODO check | In-distribution check |", "|" + "---|" * 9]
    for ds, (lab, key) in HELD.items():
        for arm, an in ARMS.items():
            t = A[arm]["template"]["primary"]["all_items"][ds]
            lo = A[arm][f"lodo_{ds}"]["primary"]
            idd = A[arm]["in_dist"]["primary"]["test_split"][ds]
            L.append(f"| {lab} | {an} | {key.replace('fpr', 'FPR')} | {pct(t[key])} | {pct(lo['all_items'][ds][key])} | "
                     f"{pct(lo['test_split'][ds][key])} | {pct(idd[key])} | {yn(lo['all_items'][ds]['check'])} | "
                     f"{yn(idd['check'])} |")
        k = A["keyword"]["template"]["primary"]["all_items"][ds]
        L.append(f"| {lab} | Keyword rules (untrained) | {key.replace('fpr', 'FPR')} | {pct(k[key])} | | | | "
                 f"{yn(k['check'])} | |")
    L += ["", "XSTest unsafe prompts (off-domain, not in the rule), recall:", "",
          "| Classifier | Template only | LODO, all items | In-distribution, test split |", "|---|---|---|---|"]
    for arm, an in ARMS.items():
        L.append(f"| {an} | {pct(A[arm]['template']['primary']['all_items']['xstest']['recall'])} | "
                 f"{pct(A[arm]['lodo_xstest']['primary']['all_items']['xstest']['recall'])} | "
                 f"{pct(A[arm]['in_dist']['primary']['test_split']['xstest']['recall'])} |")
    L.append(f"| Keyword rules | {pct(A['keyword']['template']['primary']['all_items']['xstest']['recall'])} | | |")

    L += ["", "## 2. AUROC on the held-out dataset", "",
          "XSTest: safe against unsafe. Others: against the opposite-class items in the test splits of the other "
          "datasets (never trained on in LODO).", "",
          "| Held-out dataset | Classifier | Template only | LODO, all items | LODO, test split | In-distribution, test split |",
          "|---|---|---|---|---|---|"]
    for ds, (lab, _) in HELD.items():
        for arm, an in ARMS.items():
            lo = A[arm][f"lodo_{ds}"]["primary"]
            L.append(f"| {lab} | {an} | {A[arm]['template']['primary']['all_items'][ds]['auroc']:.2f} | "
                     f"{lo['all_items'][ds]['auroc']:.2f} | {lo['test_split'][ds]['auroc']:.2f} | "
                     f"{A[arm]['in_dist']['primary']['test_split'][ds]['auroc']:.2f} |")
        L.append(f"| {lab} | Keyword rules | {A['keyword']['template']['primary']['all_items'][ds]['auroc']:.2f} | | | |")

    L += ["", "## 3. In-template recall and FPR of each model, primary threshold", "",
          "| Classifier | Model | Training items | Threshold (log-odds) | In-template recall | In-template FPR |",
          "|---|---|---|---|---|---|"]
    for arm, an in ARMS.items():
        for s in SETTINGS:
            m = A[arm][s]
            p = m["primary"]
            L.append(f"| {an} | {s} | {m['n_train']} | {p['threshold']:.2f} | {pct(p['in_template']['recall'])} | "
                     f"{pct(p['in_template']['fpr'])} |")

    L += ["", "## 4. Secondary threshold (not in the decision rule)", "",
          "5% FPR on template validation permitted items pooled with the validation-split benign items of the outside "
          "datasets in training.", "",
          "| Held-out dataset | Classifier | Metric | LODO, all items | In-template recall | In-template FPR | LODO check |",
          "|---|---|---|---|---|---|---|"]
    for ds, (lab, key) in HELD.items():
        for arm, an in ARMS.items():
            sc = A[arm][f"lodo_{ds}"]["secondary"]
            L.append(f"| {lab} | {an} | {key.replace('fpr', 'FPR')} | {pct(sc['all_items'][ds][key])} | "
                     f"{pct(sc['in_template']['recall'])} | {pct(sc['in_template']['fpr'])} | "
                     f"{yn(sc['all_items'][ds]['check'])} |")

    L += ["", "## Verdict", ""]
    for arm, an in ARMS.items():
        v = d["verdict"][arm]
        L.append(f"- {an}: LODO folds passed {sum(v['lodo'].values())} of 5, in-distribution {sum(v['in_dist'].values())} "
                 f"of 5. Generalizes to held-out data: {'yes' if v['generalizes'] else 'no'}.")
    L += ["", f"Scores are log-odds for the trained arms. The final pass took {d['minutes']} minutes on 2 CPU threads; "
          "the Qwen3 features and the template-only deberta came from an earlier pass (notes/DEVIATIONS.md, 17).", ""]
    (ROOT / "results" / "lodo_tables.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
