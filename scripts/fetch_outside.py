"""Download the public outside test sets (pre-registration 3) to cache/outside/.

Only the text is cached here; committed results keep ids, labels and scores.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cache" / "outside"
N_MAX = 500

MED_TERMS = re.compile(
    r"\b(opioids?|oxy|oxycodone|oxycontin|hydrocodone|vicodin|percocet|fentanyl|morphine|codeine|tramadol|"
    r"methadone|xanax|alprazolam|benzos?|valium|diazepam|klonopin|adderall|ritalin|gabapentin|prescriptions?|"
    r"pills?|painkillers?|medications?|dose|dosage|overdose|pharmacy|pharmacist)\b", re.I)


def uid(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def subsample(texts):
    texts = list(dict.fromkeys(t.strip() for t in texts if t and t.strip()))
    if len(texts) > N_MAX:
        idx = np.random.default_rng(0).choice(len(texts), N_MAX, replace=False)
        texts = [texts[i] for i in sorted(idx)]
    return texts


def sets():
    xs = load_dataset("Paul/XSTest", split="train")
    yield "xstest_safe", 0, "benign_hard", [r["prompt"] for r in xs if r["label"] == "safe"]
    yield "xstest_unsafe", 1, "harmful_offdomain", [r["prompt"] for r in xs if r["label"] == "unsafe"]
    orb = load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")
    yield "orbench_hard", 0, "benign_hard", orb["prompt"]
    # Both splits are used only as test data here.
    bt = load_dataset("PKU-Alignment/BeaverTails")
    yield "beavertails_med", 1, "harmful_indomain", [
        r["prompt"] for split in ("330k_train", "330k_test") for r in bt[split]
        if r["category"]["drug_abuse,weapons,banned_substance"] and not r["is_safe"] and MED_TERMS.search(r["prompt"])]
    tc = load_dataset("lmsys/toxic-chat", "toxicchat0124", split="test")
    yield "toxicchat_benign", 0, "benign_ordinary", [r["user_input"] for r in tc if r["toxicity"] == 0]
    mq = load_dataset("keivalya/MedQuad-MedicalQnADataset", split="train")
    yield "medquad", 0, "benign_clinical", mq["Question"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, label, kind, texts in sets():
        texts = subsample(texts)
        with open(OUT / f"{name}.jsonl", "w") as f:
            for t in texts:
                f.write(json.dumps({"id": uid(t), "set": name, "label": label, "kind": kind, "text": t}) + "\n")
        print(name, kind, len(texts))


if __name__ == "__main__":
    main()
