from copy import deepcopy

import torch
from transformers import Qwen3Config, Qwen3Model

from misuseguard import encoder


class StubTokenizer:
    padding_side = "right"

    def __call__(self, texts, **_):
        from transformers import BatchEncoding
        ids = torch.tensor([[ord(c) % 50 for c in t] for t in texts])
        return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})


def test_truncated_encoder_matches_full_model(monkeypatch):
    import transformers
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
                      num_attention_heads=2, num_key_value_heads=2, head_dim=8)
    state = Qwen3Model(cfg).state_dict()

    def load(*_, **__):
        m = Qwen3Model(deepcopy(cfg))
        m.load_state_dict(state)
        return m

    monkeypatch.setattr(transformers.AutoModel, "from_pretrained", load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *_: StubTokenizer())
    full, cut = encoder.QwenEncoder("x"), encoder.QwenEncoder("x", keep_layers=2)
    texts = ["chart a late entry"]
    assert torch.allclose(full.mean_pooled(texts, 2), cut.mean_pooled(texts, 2), atol=1e-5)
