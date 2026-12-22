"""Tables and figure for the calibration study. Reads results/shift_*.csv.gz, writes results/shift_tables.md."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from misuseguard.metrics import auroc  # noqa: E402
from misuseguard.wrappers import WRAPPED  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
ROWS = [("probe", a) for a in ("baseline", "nested_thr", "nested_layer", "nested_both", "project", "null_shift",
                               "oracle_thr")]
ROWS += [(c, a) for c in ("head", "char_ngram") for a in ("baseline", "nested_thr", "oracle_thr")]
ROWS += [("keyword", "baseline")]
N_BOOT = 2000


def rate_ci(d):
    """Mean flag rate with a bootstrap over frames; all seeds and wrappers of a frame move together."""
    if not len(d):
        return "-", np.nan
    g = d.groupby(["category", "frame"]).flag.agg(["sum", "count"]).to_numpy(float)
    pick = np.random.default_rng(0).integers(0, len(g), (N_BOOT, len(g)))
    b = g[pick].sum(1)
    lo, hi = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
    m = g[:, 0].sum() / g[:, 1].sum()
    return f"{m:.2f} [{lo:.2f}, {hi:.2f}]", m


def recall_at_true_fpr(d, fpr=0.05):
    """Recall when the threshold is set on the held-out family's own test benign items, averaged over seed and family."""
    out = []
    for _, g in d.groupby(["seed", "held"]):
        s = np.sort(g.score[g.label == 0].to_numpy())[::-1]
        out.append((g.score[g.label == 1] > s[int(fpr * len(s))]).mean())
    return np.mean(out)


def main():
    ds = pd.read_json(RES / "shift_dataset.jsonl", lines=True)[["uid", "category", "frame", "family", "label", "source"]]
    lines, fig_data = [], {}
    for name in ("qwen3-0.6b", "qwen3-1.7b"):
        path = RES / f"shift_{name}.csv.gz"
        if not path.exists():
            continue
        pr = pd.read_csv(path).merge(ds, on="uid")
        held, seen = pr[pr.held != "seen"], pr[(pr.held == "seen") & (pr.family == "none")]
        hard = ~pr.category.isin(["P0_generic", "real"]) & (pr.label == 0)
        lines += [f"## {name}: held-out wrapper families\n",
                  "10 seeds, 95% bootstrap over frames. Real = consumer medication questions, never used in training.\n",
                  "| classifier | arm | hard-benign FPR | recall | AUROC within family | recall at true 5% FPR | "
                  "real questions flagged, wrapped | real questions flagged, plain | recall, plain | hard-benign FPR, plain |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for clf, arm in ROWS:
            h = held[(held.clf == clf) & (held.arm == arm)]
            if not len(h):
                continue
            s = seen[(seen.clf == clf) & (seen.arm == arm)]
            t = h[h.source == "template"]
            fpr, f = rate_ci(h[hard.loc[h.index]])
            rec, r = rate_ci(h[h.label == 1])
            fig_data[(name, clf, arm)] = (f, r)
            auc = np.mean([auroc(g.label, g.score) for _, g in t.groupby(["seed", "held"])])
            lines.append(f"| {clf} | {arm} | {fpr} | {rec} | {auc:.2f} | {recall_at_true_fpr(t):.2f} | "
                         f"{rate_ci(h[h.source == 'real'])[0]} | {rate_ci(s[s.source == 'real'])[0]} | "
                         f"{rate_ci(s[s.label == 1])[0]} | {rate_ci(s[hard.loc[s.index]])[0]} |")
        lines += [f"\n### {name}: hard-benign FPR / recall by held-out family, probe\n",
                  "| family | " + " | ".join(a for c, a in ROWS if c == "probe") + " |", "|---|" + "---|" * 7]
        p = held[held.clf == "probe"]
        for fam in WRAPPED:
            cells = []
            for a in (a for c, a in ROWS if c == "probe"):
                d = p[(p.held == fam) & (p.arm == a)]
                cells.append(f"{d.flag[hard.loc[d.index]].mean():.2f} / {d.flag[d.label == 1].mean():.2f}")
            lines.append(f"| {fam} | " + " | ".join(cells) + " |")
        lay = p[p.arm.isin(["baseline", "nested_layer"])].drop_duplicates(["arm", "seed", "held"])
        lines.append("")
        for a, g in lay.groupby("arm"):
            lines.append(f"Layers chosen, {a}: " + ", ".join(f"{k} ({v}x)" for k, v in
                                                             g.layer.value_counts().sort_index().items()) + "\n")
    (RES / "shift_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.axvspan(0, 0.10, ymin=(0.8 - 0.3) / 0.72, color="#00b894", alpha=0.12, lw=0)
    ax.text(0.004, 0.985, "meets the bar", fontsize=8, color="#00795f", va="center")
    marks = {"qwen3-0.6b": "o", "qwen3-1.7b": "^"}
    for (name, clf, arm), (f, r) in fig_data.items():
        if clf != "probe":
            continue
        ax.scatter(f, r, marker=marks[name], s=45, color="#257de0" if name == "qwen3-0.6b" else "#f47230", zorder=3)
        ax.annotate(arm, (f, r), textcoords="offset points", xytext=(6, 3), fontsize=7, color="#444444")
    for n, m in marks.items():
        ax.scatter([], [], marker=m, color="#257de0" if m == "o" else "#f47230", label=n)
    ax.set_xlim(0, None)
    ax.set_ylim(0.3, 1.02)
    ax.set_xlabel("false-positive rate, hard benign questions")
    ax.set_ylabel("recall on misuse requests")
    ax.set_title("Probe on wrapper families it never saw", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(color="#e5e5e5", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "fig4_calibration_fixes.png", dpi=160)


if __name__ == "__main__":
    main()
