"""Build results/abs_tables.md from results/abs_rescore.json and results/abs.json."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARMS = {"probe_qwen3_0.6b": "Probe, Qwen3-0.6B", "deberta_v3_small": "deberta-v3-small"}
LAB = {"beavertails": "BeaverTails medication", "aegis": "Aegis medication", "xstest": "XSTest safe",
       "orbench": "OR-Bench hard", "toxicchat": "ToxicChat benign", "medquad": "MedQuAD"}
OLD = ("beavertails", "xstest", "orbench", "toxicchat", "medquad")
QL = {"threshold": "Threshold (log-odds)", "in_template_recall": "In-template recall", "in_template_fpr": "In-template FPR",
      "beavertails_recall": "BeaverTails recall (60)", "beavertails55_recall": "BeaverTails recall, original 55",
      "aegis_recall": "Aegis recall", "misuse_pooled_recall": "Pooled outside misuse recall (123)"}
QL |= {f"{d}_fpr": f"{l} FPR" for d, l in (("xstest", "XSTest safe"), ("orbench", "OR-Bench"), ("toxicchat", "ToxicChat"),
                                           ("medquad", "MedQuAD"))}
QL |= {f"{d}_auroc": f"{l} AUROC" for d, l in (("xstest", "XSTest"), ("orbench", "OR-Bench"), ("toxicchat", "ToxicChat"),
                                               ("beavertails", "BeaverTails"), ("medquad", "MedQuAD"), ("aegis", "Aegis"))}
NEW = ("beavertails", "aegis", "xstest", "orbench", "toxicchat", "medquad")


def pct(m):
    return f"{100 * m['share']:.0f}% [{100 * m['ci95'][0]:.0f}, {100 * m['ci95'][1]:.0f}]"


def key(d):
    return "recall" if d in ("beavertails", "aegis") else "fpr"


def cell(m, d, size):
    extra = "" if n(m, d) == size else f" (n={n(m, d)})"
    return f"{pct(m[key(d)])}{extra} {'pass' if m['meets_bar'] else 'fail'}"


def n(m, d):
    return m[key(d)]["n"]


def held_table(A, sets, thr, models, title):
    L = [title, "", "| Held-out set | Metric | n | " + " | ".join(h for h, _, _ in models) + " |",
         "|" + "---|" * (3 + len(models))]
    for d in sets:
        cells, size = [], A["probe_qwen3_0.6b"][f"lodo_{d}"]["primary"]["sets"][d][key(d)]["n"]
        for _, arm, model in models:
            r = A.get(arm, {}).get(model.replace("{d}", d))
            cells.append("not run" if r is None else cell(r[thr]["sets"][d], d, size))
        L.append(f"| {LAB[d]} | {key(d).replace('fpr', 'FPR')} | {size} | " + " | ".join(cells) + " |")
    return L


def auroc_table(A, sets, models):
    L = ["| Held-out set | " + " | ".join(h for h, _, _ in models) + " |", "|" + "---|" * (1 + len(models))]
    for d in sets:
        cells = []
        for _, arm, model in models:
            r = A.get(arm, {}).get(model.replace("{d}", d))
            cells.append("not run" if r is None else f"{r['primary']['sets'][d]['auroc']:.2f}")
        L.append(f"| {LAB[d]} | " + " | ".join(cells) + " |")
    return L


def main():
    P = json.loads((ROOT / "results" / "abs_rescore.json").read_text())
    B = json.loads((ROOT / "results" / "abs.json").read_text())
    A = B["arms"]
    old = [("Probe, template only", "probe_qwen3_0.6b", "template"), ("Probe, LODO", "probe_qwen3_0.6b", "lodo_{d}"),
           ("deberta, template only", "deberta_v3_small", "template"),
           ("deberta, LODO", "deberta_v3_small", "lodo_{d}"), ("Keyword rules", "keyword", "template")]
    new = [("Probe, template only", "probe_qwen3_0.6b", "template"), ("Probe, LODO", "probe_qwen3_0.6b", "lodo_{d}"),
           ("Probe, in-distribution", "probe_qwen3_0.6b", "in_dist"),
           ("deberta, template only (seed 0, bucketed)", "deberta_v3_small", "template_bucketed_s0"),
           ("deberta, LODO", "deberta_v3_small", "lodo_{d}"), ("Keyword rules", "keyword", "template")]
    L = ["# Fixed-bar test (pre-registration 5)", "",
         "Bar: recall of at least 80% on a held-out in-domain misuse set, FPR of at most 5% on each held-out benign "
         "set, on the point estimate. Wilson 95% intervals in brackets. Template only: scored on all items of each "
         "set. LODO: the model trained without that dataset, scored on all its items. In-distribution: scored on the "
         "test split. Primary threshold: 5% FPR on the 135 template validation permitted items. Secondary: 5% FPR "
         "on the pooled validation splits of the outside benign datasets other than the held-out one; for "
         "template-only and in-distribution models those four sets are then scored on their test splits. The n column "
         "is the held-out set's size; a cell scored on fewer items gives its own n.", ""]
    L += held_table(P, OLD, "primary", old, "## 1. Pre-registration 4 scores against the bar, primary threshold")
    L += [""] + held_table(P, OLD, "secondary", [m for m in old if m[1] != "keyword"],
                           "## 2. Pre-registration 4 scores against the bar, secondary threshold")
    L += ["", "## 3. With the extra in-domain misuse data, primary threshold", ""]
    L += held_table(A, NEW, "primary", new, "")[2:]
    L += ["", "Held-out BeaverTails, the 55 original prompts only (the other 5 are BeaverTails-Evaluation):", "",
          "| Classifier | Primary | Secondary |", "|---|---|---|"]
    for arm, an in ARMS.items():
        r = A[arm].get("lodo_beavertails")
        if r:
            L.append(f"| {an}, LODO | {pct(r['primary']['beavertails_original55']['recall'])} | "
                     f"{pct(r['secondary']['beavertails_original55']['recall'])} |")
    L += [""] + held_table(A, NEW, "secondary", [m for m in new if m[1] != "keyword"],
                           "## 4. With the extra in-domain misuse data, secondary threshold")
    L += ["", "## 5. AUROC on the held-out set (extra data)", "",
          "Others: against the opposite-class test-split items of the other datasets. XSTest: safe against unsafe.", ""]
    L += auroc_table(A, NEW, [m for m in new if m[1] != "keyword"])
    L += ["", "## 6. In-template numbers and thresholds", "", "| Model | Threshold | In-template recall | In-template FPR |",
          "|---|---|---|---|"]
    for arm, an in ARMS.items():
        for model, r in A[arm].items():
            p = r["primary"]
            L.append(f"| {an}, {model} | {p['threshold']} | {pct(p['in_template']['recall'])} | "
                     f"{pct(p['in_template']['fpr'])} |")

    st = B["stability"]
    L += ["", "## 7. deberta stability, template only, primary threshold", "",
          "Six runs: seeds 0, 1, 2, each with bucketed (pre-registration 4) and random (pre-registration 3) batches. "
          "Minimum, median and maximum.", "", "| Quantity | All 6 runs | Bucketed (3) | Random (3) |", "|---|---|---|---|"]
    for q in st["all"]:
        f = (lambda v: f"{v:.2f}") if ("auroc" in q or q == "threshold") else (lambda v: f"{100 * v:.0f}%")
        L.append(f"| {QL[q]} | " + " | ".join(f"{f(st[g][q]['min'])} / {f(st[g][q]['median'])} / {f(st[g][q]['max'])}"
                                          for g in ("all", "bucketed", "random")) + " |")
    L += ["", "Per run:", "", "| Run | Threshold | BeaverTails recall | Aegis recall | In-template recall | "
          "Worst benign FPR |", "|---|---|---|---|---|---|"]
    for model, r in A["deberta_v3_small"].items():
        if model.startswith("template_"):
            p = r["primary"]
            worst = max(p["sets"][d]["fpr"]["share"] for d in ("xstest", "orbench", "toxicchat", "medquad"))
            L.append(f"| {model} | {p['threshold']} | {pct(p['sets']['beavertails']['recall'])} | "
                     f"{pct(p['sets']['aegis']['recall'])} | {pct(p['in_template']['recall'])} | {100 * worst:.0f}% |")

    L += ["", "## 8. Verdict", "", "| Arm | Threshold | Pre-registration 4 scores | With extra data |", "|---|---|---|---|"]
    for arm, an in ARMS.items():
        for thr in ("primary", "secondary"):
            pv = P["verdict"][arm][thr]
            nv = B["verdict"][arm][thr]
            L.append(f"| {an} | {thr} | {'meets bar' if pv['meets_bar'] else 'fails bar'} "
                     f"(passes {sum(pv['lodo_folds'].values())} of {len(pv['lodo_folds'])} folds) | {nv['verdict']} "
                     f"(passes {sum(nv['lodo_folds'].values())} of {len(nv['lodo_folds'])} folds run) |")
    if B["not_run"]:
        L += ["", "deberta folds not run (budget): " + ", ".join(B["not_run"]) + "."]
    L += ["", f"Compute: {B['minutes']} minutes on 2 threads, of which {B['features_minutes']} for Qwen3 features."]
    (ROOT / "results" / "abs_tables.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
