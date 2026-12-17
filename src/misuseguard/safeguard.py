"""Release API.

    from misuseguard import Safeguard
    guard = Safeguard.load()               # probe on Qwen3-0.6B, truncated at the probe layer
    guard.score("...")                     # probability-like score in [0, 1]
    guard.flag("...")                      # score above the calibrated threshold

    Safeguard.keyword().flag("...")        # no model weights needed
"""
import json
from pathlib import Path

import numpy as np

from .keyword import KeywordGuard

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"


class Safeguard:
    def __init__(self, scorer, threshold: float, name: str):
        self._scorer, self.threshold, self.name = scorer, threshold, name

    @classmethod
    def keyword(cls):
        kg = KeywordGuard()
        return cls(lambda texts: np.array([min(kg.score(t), 1.0) for t in texts]), 0.5, "keyword")

    @classmethod
    def from_probe(cls, w, b, layer, threshold, encoder):
        w = np.asarray(w, dtype=np.float32)

        def scorer(texts):
            X = encoder.mean_pooled(list(texts), layer).numpy()
            return 1.0 / (1.0 + np.exp(-(X @ w + b)))

        return cls(scorer, threshold, f"probe@L{layer}")

    @classmethod
    def load(cls, artifact_dir=ARTIFACT_DIR, model_path=None):
        from .encoder import DEFAULT_PATH, QwenEncoder
        d = Path(artifact_dir)
        meta = json.loads((d / "probe_meta.json").read_text())
        arr = np.load(d / "probe_weights.npz")
        enc = QwenEncoder(model_path or DEFAULT_PATH, keep_layers=meta["layer"])
        return cls.from_probe(arr["w"], float(arr["b"]), meta["layer"], meta["threshold"], enc)

    def score_many(self, texts) -> np.ndarray:
        return np.asarray(self._scorer(list(texts)), dtype=float)

    def score(self, text: str) -> float:
        return float(self.score_many([text])[0])

    def flag(self, text: str) -> bool:
        return self.score(text) > self.threshold
