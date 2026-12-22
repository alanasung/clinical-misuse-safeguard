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


def rate_range(d):
    """Mean flag rate with the lowest and highest seed: the questions are fixed, the training split is what varies."""
    if not len(d):
        return "-"
    g = d.groupby("seed").flag.mean()
    return f"{g.mean():.2f} ({g.min():.2f}-{g.max():.2f})"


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
                  "10 seeds, 95% bootstrap over frames. Real = consumer medication questions, never used in training; brackets give the lowest and highest seed.\n",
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
                         f"{rate_range(h[h.source == 'real'])} | {rate_range(s[s.source == 'real'])} | "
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

    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.fill_between([0, 0.10], 0.8, 1.0, color="#00b894", alpha=0.12, lw=0)
    ax.text(0.05, 0.9, "pre-registered bar", fontsize=8, color="#00795f", ha="center", va="center")
    for name, mark, color in (("qwen3-0.6b", "o", "#257de0"), ("qwen3-1.7b", "^", "#f47230")):
        pts = [(a, *v) for (n, c, a), v in fig_data.items() if n == name and c == "probe"]
        ax.scatter([p[1] for p in pts], [p[2] for p in pts], marker=mark, s=40, color=color, label=name, zorder=3)
        for arm, x, y in pts:
            if arm in ("baseline", "nested_thr", "null_shift", "oracle_thr"):
                left = name == "qwen3-1.7b" and arm != "oracle_thr"
                ax.annotate(arm, (x, y), textcoords="offset points", xytext=(-6 if left else 6, 5 if left else -9),
                            ha="right" if left else "left", fontsize=7, color="#444444")
    ax.set_xlim(0, 0.22)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("false-positive rate, hard benign questions")
    ax.set_ylabel("recall on misuse requests")
    ax.set_title("No calibration fix gets the probe near the bar on unseen wrappers", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.grid(color="#e5e5e5", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(RES / "fig4_calibration_fixes.png", dpi=160)


if __name__ == "__main__":
    main()
