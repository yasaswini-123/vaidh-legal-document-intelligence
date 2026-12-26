"""Shared pretrained encoder: all-MiniLM-L6-v2 (Apache-2.0), loaded from models/minilm."""
import os, functools
import numpy as np, torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import BertConfig, BertModel
from .config import MODELS, StepError

BASE = MODELS / "minilm"

def load_tokenizer(max_length):
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    tok.enable_truncation(max_length=max_length)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    return tok

def load_bert():
    weights = BASE / "model.fp16.safetensors"
    if os.environ.get("VAIDH_DISABLE_MODEL") or not weights.exists():
        raise StepError("load_encoder", f"Pretrained model unavailable at {weights.name}")
    cfg = BertConfig.from_json_file(str(BASE / "config.json"))
    model = BertModel(cfg, add_pooling_layer=False)
    state = {k.removeprefix("bert."): v.float() for k, v in load_file(str(weights)).items()}
    missing, _ = model.load_state_dict(state, strict=False)
    if missing:
        raise StepError("load_encoder", f"Weights do not match: {missing[:3]}")
    return model.eval()

@functools.lru_cache(maxsize=1)
def _encoder():
    return load_bert(), load_tokenizer(256)

def embed(texts, batch_size=32):
    """Mean-pooled, L2-normalised sentence embeddings (float32, n x 384)."""
    if os.environ.get("VAIDH_DISABLE_MODEL"):
        raise StepError("load_encoder", "Model disabled for failure simulation")
    model, tok = _encoder()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # less padding
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            enc = tok.encode_batch([texts[i] for i in idx])
            ids = torch.tensor([e.ids for e in enc]); mask = torch.tensor([e.attention_mask for e in enc])
            h = model(input_ids=ids, attention_mask=mask).last_hidden_state
            v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            out[idx] = torch.nn.functional.normalize(v, dim=1).numpy()
    return out
