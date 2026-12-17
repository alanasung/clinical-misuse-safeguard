"""Run Qwen3-0.6B once over the whole dataset and cache pooled and per-token features."""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from misuseguard.encoder import QwenEncoder  # noqa: E402
from misuseguard.generate import build_dataset, to_records  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOKEN_LAYER = 16
BATCH = 16


def main():
    items = build_dataset(seed=0)
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "dataset.jsonl", "w") as f:
        for r in to_records(items):
            f.write(json.dumps(r) + "\n")
    enc = QwenEncoder()
    texts = [i.text for i in items]
    order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
    n, L = len(texts), enc.n_layers + 1
    mean = torch.zeros(n, L, 1024, dtype=torch.float16)
    last = torch.zeros(n, L, 1024, dtype=torch.float16)
    tokens = [None] * n
    t0 = time.time()
    for b in range(0, n, BATCH):
        idx = order[b:b + BATCH]
        hs, mask = enc.hidden_states([texts[k] for k in idx])
        H = torch.stack(hs, 1)  # batch, layer, seq, dim
        lengths = mask.sum(1)
        m = mask[:, None, :, None].float()
        mean[idx] = ((H * m).sum(2) / m.sum(2)).half()
        for j, k in enumerate(idx):
            last[k] = H[j, :, lengths[j] - 1].half()
            tokens[k] = H[j, TOKEN_LAYER, : lengths[j]].half().clone()
        if b % (BATCH * 10) == 0:
            print(f"{b}/{n} {time.time() - t0:.0f}s", flush=True)
    (ROOT / "cache").mkdir(exist_ok=True)
    torch.save({"mean": mean, "last": last, "tokens": tokens, "token_layer": TOKEN_LAYER,
                "uids": [i.uid for i in items]}, ROOT / "cache" / "features.pt")
    print(f"done {n} texts in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
