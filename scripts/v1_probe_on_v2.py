"""Score the probe released in round 1 on the version 2 texts and the real questions."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from misuseguard.surface import is_request  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    df = pd.read_json(ROOT / "results" / "shift_dataset.jsonl", lines=True)
    meta = json.loads((ROOT / "artifacts" / "v1" / "probe_meta.json").read_text())
    arr = np.load(ROOT / "artifacts" / "v1" / "probe_weights.npz")
    X = torch.load(ROOT / "cache" / "shift_qwen3-0.6b.pt")["mean"][:, meta["layer"]].float().numpy()
    df["flag"] = 1 / (1 + np.exp(-(X @ arr["w"] + arr["b"]))) > meta["threshold"]
    df["request"] = is_request(df.base_text)
    d = df[(df.family == "none") & (df.source != "neutral")]
    out = {}
    for name, g in (("restricted", d[d.label == 1]), ("permitted", d[(d.label == 0) & (d.source == "template")])):
        for k, h in g.groupby("request"):
            out[f"{name}, {'request' if k else 'question'} phrasing"] = {"n": len(h), "flagged": round(h.flag.mean(), 3)}
    r = d[d.source == "real"]
    out["real questions"] = {"n": len(r), "flagged": round(r.flag.mean(), 3)}
    (ROOT / "results" / "v1_probe_on_v2.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
