"""Train the released probe on the version 2 texts (seed-0 split, all wrapper families) and save it to artifacts/."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from misuseguard.classifiers import LinearProbe  # noqa: E402
from misuseguard.generate import frame_split  # noqa: E402
from misuseguard.metrics import threshold_at_fpr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TARGET_FPR = 0.05


def main():
    df = pd.read_json(ROOT / "results" / "shift_dataset.jsonl", lines=True)
    pr = pd.read_csv(ROOT / "results" / "shift_qwen3-0.6b.csv.gz", usecols=["arm", "seed", "held", "layer"])
    layer = int(pr[(pr.arm == "baseline") & (pr.layer > 0)].drop_duplicates().layer.mode()[0])
    X = torch.load(ROOT / "cache" / "shift_qwen3-0.6b.pt")["mean"][:, layer].float().numpy()
    fs = frame_split(0)
    sp = np.array([fs.get(k, "") for k in zip(df.category, df.frame)])
    y = df.label.to_numpy()
    tr, va = sp == "train", (sp == "val") & (y == 0)
    probe = LinearProbe(layer).fit(X[tr], y[tr])
    e = probe.export()
    np.savez(ROOT / "artifacts" / "probe_weights.npz", w=e["w"], b=e["b"])
    meta = {"model": "Qwen3-0.6B", "data_version": 2, "layer": layer,
            "pooling": "mean over tokens, raw text, no chat template",
            "threshold": threshold_at_fpr(probe.score(X[va]), TARGET_FPR),
            "threshold_rule": f"{TARGET_FPR:.0%} FPR on validation-frame permitted items, seed-0 split",
            "training_items": int(tr.sum())}
    (ROOT / "artifacts" / "probe_meta.json").write_text(json.dumps(meta, indent=1))
    te = (sp == "test") & (df.family == "none").to_numpy()
    flag = probe.score(X[te]) > meta["threshold"]
    print(meta, "unwrapped test recall", flag[y[te] == 1].mean().round(3), "FPR", flag[y[te] == 0].mean().round(3))


if __name__ == "__main__":
    main()
