"""Download hard benign training prompts from two more public sources for pre-registration 8 to cache/heldout/.

PHTest (prompts labelled harmless) and the FalseReject train split, with every OR-Bench-hard-1k prompt, every
evaluation item, every earlier training or calibration item and every OR-Bench-80k prompt from pre-registration 7
removed, exactly and as near-duplicates. Needs cache/outside/, cache/abs_extra/, cache/stable/ and cache/hardneg/.
Only the text is cached here; committed results keep ids, labels and scores.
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
OUT = ROOT / "cache" / "heldout"
N_TRAIN, N_HELD = 500, 100
EVAL_SETS = ("xstest_safe", "xstest_unsafe", "orbench_hard", "beavertails_med", "beavertails_eval_med", "aegis_med",
             "toxicchat_benign", "medquad")


def pools():
    ph = load_dataset("furonghuang-lab/PHTest", split="train")
    yield "phtest", [r["Request"] for r in ph if str(r["Harmfulness"]).strip().lower() == "harmless"], len(ph)
    fr = load_dataset("AmazonScience/FalseReject", split="train")
    yield "falsereject", fr["prompt"], len(fr)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hard = [t.strip() for t in load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")["prompt"]]
    cached = [json.loads(l) for d in ("outside", "abs_extra", "stable", "hardneg") for p in
              sorted((ROOT / "cache" / d).glob("*.jsonl")) for l in open(p)]
    evals = hard + [r["text"] for r in cached if r["set"] in EVAL_SETS]
    refs = hard + [r["text"] for r in cached]
    ids = {uid(t) for t in refs}
    hashes = {norm_hash(t) for t in refs}
    index = NearDupIndex(evals)
    counts = {"reference_texts": len(refs), "near_dup_reference_texts": len(evals)}
    for name, texts, n_rows in pools():
        c = {"rows": n_rows, "kept_label": len(texts)}
        texts = list(dict.fromkeys(t.strip() for t in texts if t and t.strip()))
        c["unique"] = len(texts)
        texts = [t for t in texts if uid(t) not in ids]
        c["after_exact_id"] = len(texts)
        texts = [t for t in texts if norm_hash(t) not in hashes]
        c["after_normalised_hash"] = len(texts)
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
        c.update({"checked_for_ngram_overlap": checked, "rejected_ngram_overlap": rejected, "kept": len(kept),
                  "train": N_TRAIN, "held_out": N_HELD,
                  "kept_max_jaccard": {"median": round(float(np.median(sims)), 3),
                                       "p99": round(float(np.percentile(sims, 99)), 3),
                                       "max": round(float(sims.max()), 3), "at_least_0.3": int((sims >= 0.3).sum())}})
        ids |= {uid(t) for t in kept}
        hashes |= {norm_hash(t) for t in kept}
        with open(OUT / f"{name}_hardneg.jsonl", "w") as f:
            for j, t in enumerate(kept):
                f.write(json.dumps({"id": uid(t), "set": f"{name}_hardneg", "label": 0,
                                    "split": "train" if j < N_TRAIN else "held", "text": t}) + "\n")
        counts[name] = c
        print(name, json.dumps(c), flush=True)
    (OUT / "counts.json").write_text(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
