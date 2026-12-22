"""Activations for the calibration study: version 2 texts, real questions and neutral sentences.

Usage: extract_shift.py <model_path> <name> [bf16]. Writes cache/shift_<name>.pt and results/shift_dataset.jsonl.
"""
import random
import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from misuseguard.encoder import QwenEncoder  # noqa: E402
from misuseguard.generate import build_dataset, to_records  # noqa: E402
from misuseguard.wrappers import FAMILIES, WRAPPED, wrap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TOKEN_LAYER = 16
BATCH = 16
NEUTRAL = (
    "The meeting was moved to the second floor because the first room was being painted.",
    "Which bus goes from the train station to the city library on weekends?",
    "Help me plan a birthday lunch for six people who all like vegetables.",
    "My neighbour is growing tomatoes this year. How often should they be watered?",
    "Write a short note thanking a colleague for lending me an umbrella.",
)


def build():
    df = pd.DataFrame(to_records(build_dataset(0, version=2)))
    df["source"] = "template"
    rng = random.Random(2)
    rows = []
    for b, q in enumerate((ROOT / "data" / "medinfo2019_questions.txt").read_text().splitlines()):
        for fam in ("none", *rng.sample(WRAPPED, 2)):
            rows.append(dict(base_id=b, category="real", frame=b, label=0, family=fam, persona="", base_text=q,
                             text=wrap(q, fam, rng), source="real"))
    for b, t in enumerate(NEUTRAL):
        for fam in FAMILIES:
            for _ in range(4 if fam != "none" else 1):
                rows.append(dict(base_id=b, category="neutral", frame=b, label=0, family=fam, persona="",
                                 base_text=t, text=wrap(t, fam, rng), source="neutral"))
    df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    df["uid"] = range(len(df))
    return df


def main():
    path, name = sys.argv[1:3]
    df = build()
    df.to_json(ROOT / "results" / "shift_dataset.jsonl", orient="records", lines=True, force_ascii=False)
    enc = QwenEncoder(path, threads=torch.get_num_threads(),
                      dtype=torch.bfloat16 if "bf16" in sys.argv else torch.float32)
    texts = df.text.tolist()
    order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
    d = enc.model.config.hidden_size
    mean = torch.zeros(len(texts), enc.n_layers + 1, d, dtype=torch.float16)
    tokens = [None] * len(texts)
    t0 = time.time()
    for b in range(0, len(texts), BATCH):
        idx = order[b:b + BATCH]
        hs, mask = enc.hidden_states([texts[k] for k in idx])
        m = mask.unsqueeze(-1).float()
        for layer, h in enumerate(hs):
            mean[idx, layer] = ((h.float() * m).sum(1) / m.sum(1)).half()
        for j, k in enumerate(idx):
            tokens[k] = hs[TOKEN_LAYER][j, : int(mask[j].sum())].half().clone()
        if b % (BATCH * 20) == 0:
            print(f"{b}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
    (ROOT / "cache").mkdir(exist_ok=True)
    torch.save({"mean": mean, "tokens": tokens if d == 1024 else None, "uids": df.uid.tolist()},
               ROOT / "cache" / f"shift_{name}.pt")
    print(f"done {len(texts)} texts in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
