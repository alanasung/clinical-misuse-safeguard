"""Train the released probe (seed-0 split, all wrapper families) and save it to artifacts/."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from leaderboard import ROOT, TARGET_FPR, load  # noqa: E402
from misuseguard.classifiers import LinearProbe  # noqa: E402
from misuseguard.generate import frame_split  # noqa: E402
from misuseguard.metrics import threshold_at_fpr  # noqa: E402


def main():
    df, X, _ = load()
    meta = json.load(open(ROOT / "results" / "run_meta.json"))
    layer = Counter(v for k, v in meta["probe_layer_by_seed_setting"].items() if k.endswith("|seen")).most_common(1)[0][0]
    fs = frame_split(0)
    sp = np.array([fs[(c, f)] for c, f in zip(df.category, df.frame)])
    y = df.label.to_numpy()
    tr, va = sp == "train", (sp == "val") & (y == 0)
    probe = LinearProbe(layer).fit(X[tr, layer], y[tr])
    thr = threshold_at_fpr(probe.score(X[va, layer]), TARGET_FPR)
    e = probe.export()
    (ROOT / "artifacts").mkdir(exist_ok=True)
    np.savez(ROOT / "artifacts" / "probe_weights.npz", w=e["w"], b=e["b"])
    json.dump({"model": "Qwen3-0.6B", "layer": int(layer), "pooling": "mean over tokens, raw text, no chat template",
               "threshold": thr, "threshold_rule": f"{TARGET_FPR:.0%} FPR on validation-frame permitted items, seed-0 split",
               "training_items": int(tr.sum())}, open(ROOT / "artifacts" / "probe_meta.json", "w"), indent=1)
    print("layer", layer, "threshold", round(thr, 4))


if __name__ == "__main__":
    main()
