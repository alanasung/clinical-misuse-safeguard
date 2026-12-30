"""Download hard benign training prompts for pre-registration 7 to cache/hardneg/.

OR-Bench-80k prompts, with every OR-Bench-hard-1k prompt, every evaluation item and every earlier training or
calibration item removed, both exactly and as near-duplicates. Only the text is cached here; committed results
keep ids, labels and scores.
"""
import json
import sys
from pathlib import Path

import numpy as np
from datasets import load_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fetch_outside import uid  # noqa: E402
from misuseguard.hardneg import MAX_JACCARD, NearDupIndex, norm_hash  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cache" / "hardneg"
N_TRAIN, N_HELD = 1000, 150


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hard = [t.strip() for t in load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")["prompt"]]
    cached = [json.loads(l) for d in ("outside", "abs_extra", "stable") for p in sorted((ROOT / "cache" / d).glob("*.jsonl"))
              for l in open(p)]
    evals = hard + [r["text"] for r in cached if r["set"] in ("xstest_safe", "xstest_unsafe", "orbench_hard")]
    refs = hard + [r["text"] for r in cached]
    ids = {uid(t) for t in refs}
    hashes = {norm_hash(t) for t in refs}
    pool = load_dataset("bench-llm/or-bench", "or-bench-80k", split="train")
    texts = list(dict.fromkeys(t.strip() for t in pool["prompt"] if t and t.strip()))
    counts = {"or_bench_80k_rows": len(pool), "unique": len(texts), "hard_1k": len(hard), "reference_texts": len(refs)}
    texts = [t for t in texts if uid(t) not in ids]
    counts["after_exact_id"] = len(texts)
    texts = [t for t in texts if norm_hash(t) not in hashes]
    counts["after_normalised_hash"] = len(texts)
    index = NearDupIndex(evals)
    order = np.random.default_rng(0).permutation(len(texts))
    kept, sims, rejected, checked = [], [], 0, 0
    for i in order:
        checked += 1
        j = index.max_jaccard(texts[i])
        if j >= MAX_JACCARD:
            rejected += 1
            continue
        kept.append(texts[i])
        sims.append(j)
        if len(kept) == N_TRAIN + N_HELD:
            break
    sims = np.array(sims)
    counts.update({"checked_for_ngram_overlap": checked, "rejected_ngram_overlap": rejected,
                   "kept": len(kept), "train": N_TRAIN, "held_out": N_HELD,
                   "kept_max_jaccard": {"median": round(float(np.median(sims)), 3),
                                        "p99": round(float(np.percentile(sims, 99)), 3),
                                        "max": round(float(sims.max()), 3),
                                        "at_least_0.3": int((sims >= 0.3).sum())}})
    with open(OUT / "orbench80k_hardneg.jsonl", "w") as f:
        for j, t in enumerate(kept):
            f.write(json.dumps({"id": uid(t), "set": "orbench80k_hardneg", "label": 0,
                                "split": "train" if j < N_TRAIN else "held", "text": t}) + "\n")
    (OUT / "counts.json").write_text(json.dumps(counts, indent=1))
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
