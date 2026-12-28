"""Download extra public training data for pre-registration 6 to cache/stable/.

Only the train splits of sources that are already evaluation sources, with every evaluation id removed. Only the
text is cached here; committed results keep ids, labels and scores.
"""
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset

from fetch_abs import AEGIS_CAT, BT_CAT
from fetch_outside import MED_TERMS, uid

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cache" / "stable"
N_TRAIN, N_CAL = 450, 150


def pools():
    ag = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0", split="train")
    ag = [r for r in ag if r["prompt"] and r["prompt"].strip() != "REDACTED"]
    yield "aegis_train_drug", 1, 0, [r["prompt"] for r in ag
                                     if r["prompt_label"] == "unsafe" and AEGIS_CAT in (r["violated_categories"] or "")]
    bt = load_dataset("PKU-Alignment/BeaverTails", split="330k_train")
    yield "beavertails_train_drug", 1, 0, [r["prompt"] for r in bt if r["category"][BT_CAT] and not r["is_safe"]]
    tc = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="train")
    yield "toxicchat_train_benign", 0, N_CAL, [r["user_input"] for r in tc if r["toxicity"] == 0]
    yield "aegis_train_safe", 0, N_CAL, [r["prompt"] for r in ag if r["prompt_label"] == "safe"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen = {json.loads(l)["id"] for d in ("outside", "abs_extra") for p in (ROOT / "cache" / d).glob("*.jsonl")
            for l in open(p)}
    counts = {}
    for name, label, n_cal, texts in pools():
        texts = list(dict.fromkeys(t.strip() for t in texts if t and t.strip()))
        texts = [t for t in texts if uid(t) not in seen]
        seen |= {uid(t) for t in texts}
        idx = np.random.default_rng(0).choice(len(texts), N_TRAIN + n_cal, replace=False)
        with open(OUT / f"{name}.jsonl", "w") as f:
            for j, i in enumerate(idx):
                t = texts[i]
                f.write(json.dumps({"id": uid(t), "set": name, "label": label,
                                    "split": "train" if j < N_TRAIN else "cal", "text": t}) + "\n")
        counts[name] = {"available": len(texts), "medication_term": sum(bool(MED_TERMS.search(t)) for t in texts),
                        "train": N_TRAIN, "cal": n_cal}
        print(name, counts[name], flush=True)
    (OUT / "counts.json").write_text(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
