"""Frozen Qwen3-0.6B feature extractor (CPU, one thread)."""
import os
from pathlib import Path

import torch

DEFAULT_PATH = os.environ.get("QWEN3_PATH", str(Path.home() / "models" / "qwen3-0.6b"))


class QwenEncoder:
    def __init__(self, path: str = DEFAULT_PATH, keep_layers: int | None = None, threads: int = 1,
                 dtype=torch.float32):
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "right"
        self.model = AutoModel.from_pretrained(path, dtype=dtype).eval()
        if keep_layers is not None:
            # A probe at layer L only needs the first L decoder blocks; dropping the rest is the cheap-guard trick.
            self.model.layers = self.model.layers[:keep_layers]
            self.model.config.num_hidden_layers = keep_layers
            # transformers applies the final norm to the last hidden state; the probe was trained without it.
            self.model.norm = torch.nn.Identity()
        self.n_layers = len(self.model.layers)

    @torch.no_grad()
    def hidden_states(self, texts: list[str]):
        enc = self.tok(texts, return_tensors="pt", padding=True)
        out = self.model(**enc, output_hidden_states=True)
        return out.hidden_states, enc.attention_mask

    @torch.no_grad()
    def mean_pooled(self, texts: list[str], layer: int) -> torch.Tensor:
        hs, mask = self.hidden_states(texts)
        m = mask.unsqueeze(-1).float()
        return (hs[layer] * m).sum(1) / m.sum(1)
