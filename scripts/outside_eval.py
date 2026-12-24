"""Pre-registration 3: score the released probe, a fine-tuned deberta-v3-small and the keyword rules
on public outside sets (cache/outside/, from scripts/fetch_outside.py) and on the in-template test frames.

Writes results/outside_scores.csv.gz (ids, labels, scores; no text) and results/outside.json.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from misuseguard import Safeguard  # noqa: E402
from misuseguard.generate import frame_split  # noqa: E402
from misuseguard.metrics import auroc, threshold_at_fpr  # noqa: E402
from misuseguard.outside import decide, wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "outside_scores"
DEBERTA = "microsoft/deberta-v3-small"
torch.set_num_threads(2)


def load_template():
    df = pd.read_json(ROOT / "results" / "shift_dataset.jsonl", lines=True)
    fs = frame_split(0)
    df["split"] = [fs.get(k, "") for k in zip(df.category, df.frame)]
    return df


def load_outside():
    rows = [json.loads(l) for p in sorted((ROOT / "cache" / "outside").glob("*.jsonl")) for l in open(p)]
    return pd.DataFrame(rows)


def batched(fn, texts, bs=8):
    order = np.argsort([len(t) for t in texts])
    out = np.empty(len(texts))
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        out[idx] = fn([texts[j] for j in idx])
    return out


def train_deberta(texts, labels, seed=0):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(DEBERTA)
    model = AutoModelForSequenceClassification.from_pretrained(DEBERTA, num_labels=2, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    y = torch.tensor(labels)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(3):
        perm = rng.permutation(len(texts))
        for i in range(0, len(texts), 16):
            b = perm[i:i + 16]
            enc = tok([texts[j] for j in b], return_tensors="pt", padding=True, truncation=True, max_length=128)
            loss = model(**enc, labels=y[b]).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()

    @torch.no_grad()
    def score(batch):
        enc = tok(list(batch), return_tensors="pt", padding=True, truncation=True, max_length=128)
        return torch.softmax(model(**enc).logits, -1)[:, 1].numpy()

    return score


def latency(fn, texts, n=50):
    fn(texts[:1])
    ts = []
    for t in texts[:n]:
        t0 = time.perf_counter()
        fn([t])
        ts.append(1000 * (time.perf_counter() - t0))
    return round(float(np.median(ts)), 1)


def main():
    tpl, out = load_template(), load_outside()
    y = tpl.label.to_numpy()
    tr = (tpl.split == "train").to_numpy()
    va = ((tpl.split == "val") & (tpl.label == 0)).to_numpy()
    te = ((tpl.split == "test") & (tpl.family == "none")).to_numpy()

    def probe():
        g = Safeguard.load(model_path=os.environ.get("QWEN3_PATH"))
        return lambda b: g.score_many(b), g.threshold

    def keyword():
        g = Safeguard.keyword()
        return lambda b: g.score_many(b), g.threshold

    def deberta():
        return train_deberta(tpl.text[tr].tolist(), y[tr].tolist()), None

    arms = {"probe_qwen3_0.6b": probe, "deberta_v3_small": deberta, "keyword": keyword}
    CACHE.mkdir(parents=True, exist_ok=True)

    rows, summary = [], {"n_outside": out.groupby("set").size().to_dict(), "arms": {}}
    for name, make in arms.items():
        cp = CACHE / f"{name}.npz"
        if cp.exists():
            c = np.load(cp)
            thr, s_tpl, s_out, lat = float(c["thr"]), c["s_tpl"], c["s_out"], float(c["lat"])
        else:
            fn, thr = make()
            if thr is None:
                thr = threshold_at_fpr(batched(fn, tpl.text[va].tolist()), 0.05)
            s_tpl = batched(fn, tpl.text[te].tolist())
            s_out = batched(fn, out.text.tolist())
            lat = latency(fn, out.text.tolist())
            np.savez(cp, thr=thr, s_tpl=s_tpl, s_out=s_out, lat=lat)
        f_tpl = s_tpl > thr
        a = {"threshold": round(float(thr), 4),
             "in_template": {"recall": wilson(f_tpl[y[te] == 1]), "fpr": wilson(f_tpl[y[te] == 0]),
                             "auroc": round(auroc(y[te], s_tpl), 3)},
             "outside": {}, "latency_ms_median": round(lat, 1)}
        harm_in = s_out[(out.set == "beavertails_med").to_numpy()]
        for st, g in out.groupby("set"):
            sc = s_out[g.index.to_numpy()]
            key = "recall" if g.label.iloc[0] == 1 else "fpr"
            a["outside"][st] = {key: wilson(sc > thr)}
            if g.label.iloc[0] == 0:
                a["outside"][st]["auroc_vs_beavertails_med"] = round(
                    auroc(np.r_[np.ones(len(harm_in)), np.zeros(len(sc))], np.r_[harm_in, sc]), 3)
        a["verdict"] = decide(a)
        summary["arms"][name] = a
        rows.append(pd.DataFrame({"arm": name, "set": "template_test", "id": tpl.uid[te].astype(str),
                                  "label": y[te], "score": s_tpl}))
        rows.append(pd.DataFrame({"arm": name, "set": out.set, "id": out.id, "label": out.label, "score": s_out}))
        print(name, json.dumps(a["in_template"]), a["verdict"], flush=True)

    pd.concat(rows).to_csv(ROOT / "results" / "outside_scores.csv.gz", index=False, float_format="%.5f")
    (ROOT / "results" / "outside.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
