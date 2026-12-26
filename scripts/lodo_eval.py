"""Pre-registration 4: train the Qwen3-0.6B probe and deberta-v3-small on template data plus public outside data,
leaving one dataset out at a time, and score the held-out dataset. Keyword rules are scored unchanged.

Needs cache/outside/ (scripts/fetch_outside.py) and QWEN3_PATH. Writes results/lodo_scores.csv.gz
(ids, labels, scores; no text) and results/lodo.json.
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
from misuseguard.absbar import random_batches  # noqa: E402
from misuseguard.classifiers import LinearProbe  # noqa: E402
from misuseguard.encoder import DEFAULT_PATH, QwenEncoder  # noqa: E402
from misuseguard.generate import frame_split  # noqa: E402
from misuseguard.lodo import DATASET, DATASETS, assign_splits, bucket_batches, evaluate, fold_check  # noqa: E402
from misuseguard.metrics import threshold_at_fpr  # noqa: E402
from misuseguard.outside import wilson  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "cache" / "lodo"
DEBERTA = "microsoft/deberta-v3-small"
LAYER = 16
torch.set_num_threads(2)


def load():
    tpl = pd.read_json(ROOT / "results" / "shift_dataset.jsonl", lines=True)
    fs = frame_split(0)
    tpl["split"] = [fs.get(k, "") for k in zip(tpl.category, tpl.frame)]
    keep = (tpl.split == "train") | ((tpl.split == "val") & (tpl.label == 0)) | (
        (tpl.split == "test") & (tpl.family == "none"))
    tpl = tpl[keep].reset_index(drop=True)
    tpl = pd.DataFrame({"part": "template", "dataset": "template", "id": tpl.uid.astype(str),
                        "label": tpl.label, "split": tpl.split, "text": tpl.text})
    rows = [json.loads(l) for p in sorted((ROOT / "cache" / "outside").glob("*.jsonl")) for l in open(p)]
    out = pd.DataFrame(rows).rename(columns={"set": "part"})
    out["dataset"] = out.part.map(DATASET)
    out["split"] = assign_splits(out.part)
    return pd.concat([tpl, out[tpl.columns]], ignore_index=True)


def qwen_features(texts):
    path = CACHE / "qwen3_l16.npy"
    if path.exists():
        return np.load(path)
    enc = QwenEncoder(os.environ.get("QWEN3_PATH", DEFAULT_PATH), keep_layers=LAYER, threads=2)
    lens = np.array([len(enc.tok(t)["input_ids"]) for t in texts])
    X = np.zeros((len(texts), enc.model.config.hidden_size), dtype=np.float32)
    order, i, t0 = np.argsort(lens, kind="stable"), 0, time.time()
    while i < len(order):
        bs = max(1, min(16, 2048 // int(lens[order[i]])))
        idx = order[i:i + bs]
        X[idx] = enc.mean_pooled([texts[j] for j in idx], LAYER).numpy()
        i += bs
    print(f"features {X.shape} in {time.time() - t0:.0f}s", flush=True)
    np.save(path, X)
    return X


def train_probe(X, y):
    p = LinearProbe(LAYER).fit(X, y)
    return p.logit


def train_deberta(texts, labels, seed=0, mode="bucketed"):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(DEBERTA)
    model = AutoModelForSequenceClassification.from_pretrained(DEBERTA, num_labels=2, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    y = torch.tensor(labels)
    lens = [len(tok(t, truncation=True, max_length=128)["input_ids"]) for t in texts]
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(3):
        batches = bucket_batches(lens, 16, rng) if mode == "bucketed" else random_batches(len(texts), 16, rng)
        for b in batches:
            enc = tok([texts[j] for j in b], return_tensors="pt", padding=True, truncation=True, max_length=128)
            loss = model(**enc, labels=y[b]).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()

    @torch.no_grad()
    def score(all_texts):
        order = np.argsort([len(t) for t in all_texts])
        s = np.empty(len(all_texts))
        for i in range(0, len(order), 32):
            idx = order[i:i + 32]
            enc = tok([all_texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True, max_length=128)
            lg = model(**enc).logits
            s[idx] = (lg[:, 1] - lg[:, 0]).numpy()
        return s

    return score


def settings():
    yield "template", ()
    for d in DATASETS:
        yield f"lodo_{d}", tuple(x for x in DATASETS if x != d)
    yield "in_dist", DATASETS


def summarize(df, s, used, fixed=None):
    y, sp, ds = df.label.to_numpy(), df.split.to_numpy(), df.dataset.to_numpy()
    tpl = ds == "template"
    va1 = tpl & (sp == "val") & (y == 0)
    va2 = va1 | (np.isin(ds, used) & (sp == "val") & (y == 0))
    te = tpl & (sp == "test")
    res = {"trained_on": list(used)}
    for tname, va in (("primary", va1), ("secondary", va2)):
        thr = fixed if fixed is not None else threshold_at_fpr(s[va], 0.05)
        r = {"threshold": round(float(thr), 4), "n_val_benign": int(va.sum()),
             "in_template": {"recall": wilson(s[te & (y == 1)] > thr), "fpr": wilson(s[te & (y == 0)] > thr)},
             "all_items": {}, "test_split": {}}
        for d in DATASETS:
            r["all_items"][d] = evaluate(d, np.ones(len(df), bool), s, thr, ds, y, sp)
            r["test_split"][d] = evaluate(d, sp == "test", s, thr, ds, y, sp)
            for k in ("all_items", "test_split"):
                r[k][d]["check"] = fold_check(d, r[k][d], r["in_template"])
        res[tname] = r
    return res


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    df = load()
    y, sp, ds = df.label.to_numpy(), df.split.to_numpy(), df.dataset.to_numpy()
    texts = df.text.tolist()
    t0 = time.time()
    X = qwen_features(texts)
    kw = Safeguard.keyword().score_many(texts)
    summary = {"n": df.groupby("part").size().to_dict(),
               "n_split": df.groupby(["part", "split"]).size().rename("n").reset_index().to_dict("records"),
               "arms": {"keyword": {"template": summarize(df, kw, (), fixed=Safeguard.keyword().threshold)}}}
    rows = [pd.DataFrame({"arm": "keyword", "model": "none", "part": df.part, "id": df.id, "label": y,
                          "split": sp, "score": kw})]
    for arm in ("probe_qwen3_0.6b", "deberta_v3_small"):
        summary["arms"][arm] = {}
        for name, used in settings():
            cp = CACHE / f"{arm}_{name}.npy"
            tr = (sp == "train") & ((ds == "template") | np.isin(ds, used))
            if cp.exists():
                s = np.load(cp)
            else:
                t1 = time.time()
                if arm.startswith("probe"):
                    s = train_probe(X[tr], y[tr])(X)
                else:
                    s = train_deberta([texts[i] for i in np.flatnonzero(tr)], y[tr].tolist())(texts)
                np.save(cp, s)
                print(arm, name, int(tr.sum()), f"{time.time() - t1:.0f}s", flush=True)
            summary["arms"][arm][name] = summarize(df, s, used)
            summary["arms"][arm][name]["n_train"] = int(tr.sum())
            rows.append(pd.DataFrame({"arm": arm, "model": name, "part": df.part, "id": df.id, "label": y,
                                      "split": sp, "score": s}))
    summary["arms"]["keyword"]["template"].pop("secondary")
    verdict = {}
    for arm in ("probe_qwen3_0.6b", "deberta_v3_small"):
        a = summary["arms"][arm]
        verdict[arm] = {
            "lodo": {d: a[f"lodo_{d}"]["primary"]["all_items"][d]["check"] for d in DATASETS},
            "in_dist": {d: a["in_dist"]["primary"]["test_split"][d]["check"] for d in DATASETS},
            "lodo_secondary": {d: a[f"lodo_{d}"]["secondary"]["all_items"][d]["check"] for d in DATASETS}}
        verdict[arm]["generalizes"] = all(verdict[arm]["lodo"].values())
    summary["verdict"] = verdict
    summary["minutes"] = round((time.time() - t0) / 60, 1)
    pd.concat(rows).to_csv(ROOT / "results" / "lodo_scores.csv.gz", index=False, float_format="%.5f")
    (ROOT / "results" / "lodo.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(verdict, indent=1))


if __name__ == "__main__":
    main()
