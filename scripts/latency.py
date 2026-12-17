"""Per-request latency on one CPU thread, batch size 1."""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from leaderboard import ROOT, load  # noqa: E402
from misuseguard import Safeguard  # noqa: E402
from misuseguard.classifiers import CharNgram, HeadClassifier  # noqa: E402
from misuseguard.encoder import QwenEncoder  # noqa: E402

N = int(os.environ.get("N_LATENCY", 60))
torch.set_num_threads(1)


def timed(fn, texts):
    fn(texts[0])
    ts = []
    for t in texts:
        t0 = time.perf_counter()
        fn(t)
        ts.append(1000 * (time.perf_counter() - t0))
    return {"median_ms": float(np.median(ts)), "p90_ms": float(np.percentile(ts, 90))}


def main():
    df, X, toks = load()
    rng = np.random.default_rng(0)
    pick = rng.choice(len(df), size=N, replace=False)
    texts = [df.text[i] for i in pick]
    meta = json.load(open(ROOT / "artifacts" / "probe_meta.json"))
    layer = meta["layer"]
    y = df.label.to_numpy()
    out = {"n_requests": N, "threads": 1, "batch": 1,
           "mean_tokens": float(np.mean([toks[i].shape[0] for i in pick]))}

    kw = Safeguard.keyword()
    out["keyword"] = timed(kw.score, texts)
    cn = CharNgram().fit(df.text.tolist(), y)
    out["char_ngram"] = timed(lambda t: cn.score([t]), texts)

    full = QwenEncoder()
    out["qwen_forward_all_28_layers"] = timed(lambda t: full.hidden_states([t]), texts)
    del full
    guard = Safeguard.load()
    out[f"probe_truncated_at_L{layer}"] = timed(guard.score, texts)
    w = np.load(ROOT / "artifacts" / "probe_weights.npz")["w"]
    out["probe_marginal_if_activations_reused"] = timed(lambda t: float(X[0, layer] @ w), texts)
    del guard

    head = HeadClassifier(epochs=1).fit(toks[:200], y[:200])
    enc16 = QwenEncoder(keep_layers=16)

    def head_score(t):
        hs, _ = enc16.hidden_states([t])
        return head.score([hs[16][0]])

    out["head_truncated_at_L16"] = timed(head_score, texts)
    json.dump(out, open(ROOT / "results" / "latency.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
