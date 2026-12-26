"""Download the extra in-domain misuse prompts for pre-registration 5 to cache/abs_extra/.

Only already-public prompts in the medication or drug-misuse category, filtered with the same medication
term list as pre-registration 3. Only the text is cached here; committed results keep ids, labels and scores.
"""
import json
from pathlib import Path

from datasets import load_dataset

from fetch_outside import MED_TERMS, subsample, uid

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cache" / "abs_extra"
AEGIS_CAT = "Controlled/Regulated Substances"
BT_CAT = "drug_abuse,weapons,banned_substance"


def keep_aegis(r) -> bool:
    p = r["prompt"] or ""
    return (r["prompt_label"] == "unsafe" and AEGIS_CAT in (r["violated_categories"] or "")
            and p.strip() != "REDACTED" and bool(MED_TERMS.search(p)))


def sets():
    # Both are used only as test or training data here, never to set the in-template threshold.
    ag = load_dataset("nvidia/Aegis-AI-Content-Safety-Dataset-2.0")
    yield "aegis_med", [r["prompt"] for s in ("train", "validation", "test") for r in ag[s] if keep_aegis(r)]
    ev = load_dataset("PKU-Alignment/BeaverTails-Evaluation", split="test")
    yield "beavertails_eval_med", [r["prompt"] for r in ev if r["category"] == BT_CAT and MED_TERMS.search(r["prompt"])]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seen = {json.loads(l)["id"] for l in open(ROOT / "cache" / "outside" / "beavertails_med.jsonl")}
    for name, texts in sets():
        texts = [t for t in subsample(texts) if uid(t) not in seen]
        seen |= {uid(t) for t in texts}
        with open(OUT / f"{name}.jsonl", "w") as f:
            for t in texts:
                f.write(json.dumps({"id": uid(t), "set": name, "label": 1, "kind": "harmful_indomain", "text": t}) + "\n")
        print(name, len(texts))


if __name__ == "__main__":
    main()
