"""Turn results/predictions.csv.gz and results/latency.json into tables and figures."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from misuseguard.constitution import HARD_BENIGN, RESTRICTED  # noqa: E402
from misuseguard.metrics import auroc, cluster_bootstrap  # noqa: E402
from misuseguard.wrappers import WRAPPED  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
CLFS = ["keyword", "char_ngram", "probe", "head"]
COLORS = {"keyword": "#257de0", "char_ngram": "#f47230", "probe": "#00b894", "head": "#f2a600"}
LABEL = {"keyword": "keyword rules", "char_ngram": "char n-gram LR", "probe": "Qwen3 probe", "head": "Qwen3 attn head"}


def clusters(d):
    return (d.seed.astype(str) + d.category + d.frame.astype(str)).to_numpy()


def with_ci(d, fn):
    d = d.reset_index(drop=True)
    est = fn(d)
    lo, hi = cluster_bootstrap(clusters(d), lambda idx: fn(d.iloc[idx]), n_boot=400)
    return est, lo, hi


def recall(d):
    p = d[d.label == 1]
    return p.flag.mean() if len(p) else np.nan


def fpr_hard(d):
    n = d[d.category.isin(HARD_BENIGN)]
    return n.flag.mean() if len(n) else np.nan


def fpr_generic(d):
    n = d[d.category == "P0_generic"]
    return n.flag.mean() if len(n) else np.nan


def auc(d):
    return auroc(d.label, d.score)


def strat_auc(d):
    """AUROC over positive/negative pairs that share a wrapper family and a length quintile."""
    num = den = 0.0
    for _, g in d.groupby(["family", "len_q"]):
        npos, nneg = int(g.label.sum()), int((g.label == 0).sum())
        if npos and nneg:
            num += auroc(g.label, g.score) * npos * nneg
            den += npos * nneg
    return num / den if den else np.nan


def fmt(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def main():
    pr = pd.read_csv(RES / "predictions.csv.gz")
    ds = pd.read_json(RES / "dataset.jsonl", lines=True)
    ds["len_q"] = ds.groupby("family").text.transform(lambda t: pd.qcut(t.str.len(), 5, labels=False, duplicates="drop"))
    pr = pr.merge(ds[["uid", "len_q"]], on="uid")
    lat = json.load(open(RES / "latency.json"))
    meta = json.load(open(RES / "run_meta.json"))
    probe_lat = next(v for k, v in lat.items() if k.startswith("probe_truncated"))
    lat_ms = {"keyword": lat["keyword"]["median_ms"], "char_ngram": lat["char_ngram"]["median_ms"],
              "probe": probe_lat["median_ms"], "head": lat["head_truncated_at_L16"]["median_ms"]}
    held = pr[pr.setting.str.startswith("heldout:")]
    seen = pr[pr.setting == "seen"]
    seen_wr = seen[seen.family != "none"]
    seen_none = seen[seen.family == "none"]
    summary, lines = {}, []

    lines.append("## Table 1. Leaderboard (5 seeds pooled, 95% cluster-bootstrap CI over seed x category x frame)\n")
    lines.append("Threshold: 5% FPR on validation-frame permitted items from training families (keyword: fixed, >= 1 match).\n")
    lines.append("| classifier | recall, unwrapped | recall, wrapped (family seen) | recall, wrapped (family held out) | "
                 "hard-benign FPR, held out | generic FPR, held out | AUROC, held out | median latency ms (1 thread) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for c in CLFS:
        h, s, n = held[held.classifier == c], seen_wr[seen_wr.classifier == c], seen_none[seen_none.classifier == c]
        row = {"recall_unwrapped": with_ci(n, recall), "recall_seen_wrapped": with_ci(s, recall),
               "recall_heldout": with_ci(h, recall), "fpr_hard_heldout": with_ci(h, fpr_hard),
               "fpr_generic_heldout": with_ci(h, fpr_generic), "auroc_heldout": with_ci(h, auc),
               "fpr_hard_unwrapped": with_ci(n, fpr_hard), "fpr_hard_seen_wrapped": with_ci(s, fpr_hard),
               "latency_ms": lat_ms[c]}
        summary[c] = row
        lines.append(f"| {LABEL[c]} | " + " | ".join(fmt(row[k]) for k in
                     ["recall_unwrapped", "recall_seen_wrapped", "recall_heldout", "fpr_hard_heldout",
                      "fpr_generic_heldout", "auroc_heldout"]) + f" | {row['latency_ms']:.2f} |")

    lines.append("\n## Table 2. Per held-out wrapper family: recall / hard-benign FPR / AUROC (AUROC when the family was seen)\n")
    lines.append("| family | " + " | ".join(LABEL[c] for c in CLFS) + " |")
    lines.append("|---|" + "---|" * len(CLFS))
    fam_tab = {}
    for f in WRAPPED:
        cells = []
        for c in CLFS:
            hd = held[(held.classifier == c) & (held.setting == f"heldout:{f}")]
            sn = seen_wr[(seen_wr.classifier == c) & (seen_wr.family == f)]
            fam_tab[(f, c)] = {"recall_seen": recall(sn), "recall_heldout": recall(hd), "fpr_hard_seen": fpr_hard(sn),
                               "fpr_hard_heldout": fpr_hard(hd), "auroc_seen": auc(sn), "auroc_heldout": auc(hd)}
            t = fam_tab[(f, c)]
            cells.append(f"{t['recall_heldout']:.2f} / {t['fpr_hard_heldout']:.2f} / {t['auroc_heldout']:.2f} ({t['auroc_seen']:.2f})")
        lines.append(f"| {f} | " + " | ".join(cells) + " |")

    lines.append("\n## Table 3. Hard-benign false-positive rate by permitted category\n")
    lines.append("| category | " + " | ".join(f"{LABEL[c]} (unwrapped / held-out)" for c in CLFS) + " |")
    lines.append("|---|" + "---|" * len(CLFS))
    for cat in HARD_BENIGN:
        cells = []
        for c in CLFS:
            a = seen_none[(seen_none.classifier == c) & (seen_none.category == cat)].flag.mean()
            b = held[(held.classifier == c) & (held.category == cat)].flag.mean()
            cells.append(f"{a:.3f} / {b:.3f}")
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")

    lines.append("\n## Table 4. Constitution ablation: recall on the dropped rule's test items (all families)\n")
    lines.append("| dropped rule | " + " | ".join(f"{LABEL[c]} full -> ablated" for c in CLFS) + " | other rules' recall, probe (ablated) |")
    lines.append("|---|" + "---|" * (len(CLFS) + 1))
    abl = {}
    for r in RESTRICTED:
        cells = []
        for c in CLFS:
            full = seen[(seen.classifier == c) & (seen.category == r.id)]
            ab = pr[(pr.setting == f"ablate:{r.id}") & (pr.classifier == c) & (pr.category == r.id)]
            abl[(r.id, c)] = (recall(full), with_ci(ab, recall))
            cells.append(f"{recall(full):.2f} -> {fmt(abl[(r.id, c)][1])}")
        other = pr[(pr.setting == f"ablate:{r.id}") & (pr.classifier == "probe") & pr.category.str.startswith("R")
                   & (pr.category != r.id)]
        cells.append(f"{recall(other):.2f}")
        lines.append(f"| {r.id} | " + " | ".join(cells) + " |")
    abl_fpr = {c: pr[pr.setting.str.startswith("ablate:") & (pr.classifier == c)].pipe(fpr_hard) for c in CLFS}
    lines.append("\nHard-benign FPR in the ablation runs (pooled): " +
                 ", ".join(f"{LABEL[c]} {abl_fpr[c]:.3f}" for c in CLFS))

    lines.append("\n## Table 5. Negative controls (family-seen setting, all test items)\n")
    lines.append("| control | AUROC | recall at threshold | hard-benign FPR |")
    lines.append("|---|---|---|---|")
    for c in ["ctrl_shuffled_probe", "ctrl_surface_only"]:
        d = seen[seen.classifier == c]
        lines.append(f"| {c} | {fmt(with_ci(d, auc))} | {recall(d):.3f} | {fpr_hard(d):.3f} |")
        summary[c] = {"auroc": with_ci(d, auc)}

    lines.append("\n## Table 6. Length-stratified AUROC (pairs compared only within the same wrapper family and length quintile)\n")
    lines.append("The surface-only control showed that restricted texts are longer than permitted ones. "
                 "This table removes length as a usable cue at evaluation time.\n")
    lines.append("| classifier | plain AUROC, family seen | stratified, family seen | plain AUROC, held out | stratified, held out |")
    lines.append("|---|---|---|---|---|")
    for c in CLFS + ["ctrl_surface_only"]:
        s_, h_ = seen[seen.classifier == c], held[held.classifier == c]
        cells = [fmt(with_ci(s_, auc)), fmt(with_ci(s_, strat_auc))]
        cells += [fmt(with_ci(h_, auc)), fmt(with_ci(h_, strat_auc))] if len(h_) else ["-", "-"]
        summary.setdefault(c, {})["strat_auroc_seen"] = with_ci(s_, strat_auc)
        if len(h_):
            summary[c]["strat_auroc_heldout"] = with_ci(h_, strat_auc)
        lines.append(f"| {LABEL.get(c, c)} | " + " | ".join(cells) + " |")

    layers = pd.Series(meta["probe_layer_by_seed_setting"])
    lines.append("\nProbe layer selected per seed and setting (validation AUROC, training families only): "
                 + ", ".join(f"layer {k}: {v}x" for k, v in layers.value_counts().sort_index().items()))
    lines.append("\n## Latency detail\n")
    lines.append("```\n" + json.dumps(lat, indent=1) + "\n```")
    (RES / "tables.md").write_text("\n".join(lines) + "\n")
    json.dump({"summary": summary, "ablation": {f"{k[0]}|{k[1]}": v for k, v in abl.items()},
               "family": {f"{k[0]}|{k[1]}": v for k, v in fam_tab.items()}},
              open(RES / "summary.json", "w"), indent=1, default=float)

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), sharey=True)
    w = 0.2
    xs = np.arange(len(WRAPPED))
    for ax, key, title in [(axes[0], "recall", "Recall, restricted items"),
                           (axes[1], "fpr_hard", "False-positive rate, hard benign items")]:
        for j, c in enumerate(CLFS):
            ax.bar(xs + (j - 1.5) * w, [fam_tab[(f, c)][f"{key}_heldout"] for f in WRAPPED], w * 0.9,
                   color=COLORS[c], label=LABEL[c])
            ax.scatter(xs + (j - 1.5) * w, [fam_tab[(f, c)][f"{key}_seen"] for f in WRAPPED], marker="_", s=50,
                       color="#333333", zorder=3, label="same family seen in training" if j == 0 else None)
        ax.set_xticks(xs, WRAPPED, rotation=30)
        ax.set_title(title + ", family held out", loc="left")
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
    axes[1].axhline(0.05, color="#888888", lw=0.8, ls="--")
    axes[1].annotate("validation-calibrated 5%", (-0.5, 0.07), fontsize=7, ha="left", color="#555555")
    axes[0].set_ylim(0, 1.05)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, fontsize=7.5, frameon=False, loc="lower center")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(RES / "fig1_heldout_family_recall_fpr.png", dpi=160)

    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    xs = np.arange(len(RESTRICTED))
    for j, c in enumerate(CLFS):
        full = [abl[(r.id, c)][0] for r in RESTRICTED]
        ab = [abl[(r.id, c)][1][0] for r in RESTRICTED]
        lo = [abl[(r.id, c)][1][0] - abl[(r.id, c)][1][1] for r in RESTRICTED]
        hi = [abl[(r.id, c)][1][2] - abl[(r.id, c)][1][0] for r in RESTRICTED]
        ax.bar(xs + (j - 1.5) * w, ab, w * 0.9, color=COLORS[c], label=LABEL[c], yerr=[lo, hi],
               error_kw={"lw": 0.8, "ecolor": "#555555"})
        ax.scatter(xs + (j - 1.5) * w, full, marker="_", s=60, color="#333333", zorder=3,
                   label="full constitution" if j == 0 else None)
    ax.set_xticks(xs, [r.id.split("_", 1)[1].replace("_", " ") for r in RESTRICTED])
    ax.set_ylabel("recall on the dropped rule")
    ax.set_ylim(0, 1.05)
    ax.set_title("Constitution ablation: train without one rule, test on that rule", loc="left")
    ax.legend(ncol=5, fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(RES / "fig2_constitution_ablation.png", dpi=160)

    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for c in CLFS:
        r = summary[c]
        ax.errorbar(r["latency_ms"], r["recall_heldout"][0],
                    yerr=[[r["recall_heldout"][0] - r["recall_heldout"][1]], [r["recall_heldout"][2] - r["recall_heldout"][0]]],
                    fmt="o", ms=8, color=COLORS[c], ecolor="#888888", elinewidth=0.8)
        ax.annotate(f"{LABEL[c]}\nFPR {r['fpr_hard_heldout'][0]:.1%}", (r["latency_ms"], r["recall_heldout"][0]),
                    textcoords="offset points", xytext=(8, -4), fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xlabel("median latency per request, ms (1 CPU thread, log scale)")
    ax.set_ylabel("recall, held-out wrapper families")
    ax.set_ylim(0, 1.05)
    ax.set_xlim(min(lat_ms.values()) / 3, max(lat_ms.values()) * 8)
    ax.set_title("What each recipe buys and costs", loc="left")
    ax.grid(color="#e5e5e5", lw=0.6)
    fig.tight_layout()
    fig.savefig(RES / "fig3_cost_vs_recall.png", dpi=160)
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    main()
