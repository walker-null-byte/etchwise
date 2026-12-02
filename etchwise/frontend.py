"""Model loaders: sklearn MLP, torch Sequential, npz/safetensors weights, HF LLM config."""
from __future__ import annotations
import json
import re
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .ir import MLP, Layer


def from_sklearn(clf, name="sklearn_mlp") -> MLP:
    """sklearn MLPClassifier/Regressor (ReLU hidden). Output = pre-softmax logits."""
    act = getattr(clf, "activation", "relu")
    if act != "relu":
        raise ValueError("only ReLU activation is supported")
    n = len(clf.coefs_)
    return MLP([Layer(np.asarray(W).T.astype(np.float64), np.asarray(b, dtype=np.float64), relu=i < n - 1)
                for i, (W, b) in enumerate(zip(clf.coefs_, clf.intercepts_))], name)


def from_torch(seq, name="torch_mlp") -> MLP:
    import torch.nn as nn
    layers, mods = [], list(seq)
    for i, m in enumerate(mods):
        if isinstance(m, nn.Linear):
            relu = i + 1 < len(mods) and isinstance(mods[i + 1], nn.ReLU)
            b = m.bias.detach().double().numpy() if m.bias is not None else np.zeros(m.out_features)
            layers.append(Layer(m.weight.detach().double().numpy(), b, relu))
        elif isinstance(m, (nn.ReLU, nn.Flatten, nn.Identity)):
            continue
        else:
            raise ValueError(f"unsupported module {type(m).__name__}")
    layers[-1].relu = False
    return MLP(layers, name)


def _from_tensors(tensors: dict, name) -> MLP:
    """Pair '<prefix>.weight'/'<prefix>.bias' (or W0/b0 style) in numeric order."""
    items = []
    for k, v in tensors.items():
        m = re.match(r"^(.*?)(?:\.)?weight$", k) or re.match(r"^W(\d+)$", k)
        if m and np.ndim(v) == 2:
            pre = m.group(1)
            nums = re.findall(r"\d+", k)
            bias = next((tensors[c] for c in (f"{pre}.bias", f"{pre}bias", f"b{pre}") if c in tensors), None)
            items.append((int(nums[-1]) if nums else len(items), np.asarray(v, np.float64), bias))
    if not items:
        raise ValueError("no 2-D weight tensors found (expected '*.weight' or 'W0','W1',...)")
    items.sort(key=lambda t: t[0])
    layers = []
    for i, (_, W, b) in enumerate(items):
        b = np.zeros(W.shape[0]) if b is None else np.asarray(b, np.float64)
        layers.append(Layer(W, b, relu=i < len(items) - 1))
    return MLP(layers, name)


def load_model(path, name=None) -> MLP:
    p = Path(path)
    name = name or p.stem
    if p.suffix == ".npz":
        z = np.load(p)
        return _from_tensors({k: z[k] for k in z.files if k != "calib"}, name)
    if p.suffix == ".safetensors":
        from safetensors.numpy import load_file
        return _from_tensors(load_file(str(p)), name)
    if p.suffix in (".pt", ".pth"):
        import torch
        obj = torch.load(p, weights_only=False)
        if hasattr(obj, "state_dict") and not isinstance(obj, dict):
            return from_torch(obj, name)
        return _from_tensors({k: v.double().numpy() for k, v in obj.items()}, name)
    raise ValueError(f"unsupported model file {p.suffix}")


def load_calib(path):
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p)
    return np.load(p)["calib"]


# ------------------------------------------------------------- LLM arch spec
@dataclass
class ArchSpec:
    name: str
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    tie_embeddings: bool = False
    gated_mlp: bool = True
    attention_bias: bool = False
    mlp_bias: bool = False
    norms_per_layer: int = 2
    qk_norm: bool = False
    max_position: int = 8192
    sliding_window: int = 0     # local-attention window (0 = all layers global)
    global_every: int = 0       # every N-th layer is global (gemma3: 6)


def load_hf_config(path) -> ArchSpec:
    """Read an HF-style config.json (architecture numbers only)."""
    p = Path(path)
    c = json.loads(p.read_text())
    c = c.get("text_config", c)
    h = c["hidden_size"]
    nh = c["num_attention_heads"]
    mt = str(c.get("model_type", ""))
    gemma3 = mt.startswith("gemma3")
    return ArchSpec(
        name=c.get("_name", p.stem), hidden_size=h, intermediate_size=c["intermediate_size"],
        num_layers=c["num_hidden_layers"], num_heads=nh,
        num_kv_heads=c.get("num_key_value_heads", nh), head_dim=c.get("head_dim", h // nh),
        vocab_size=c["vocab_size"], tie_embeddings=bool(c.get("tie_word_embeddings", False)),
        gated_mlp=c.get("gated_mlp", True), attention_bias=bool(c.get("attention_bias", False)),
        mlp_bias=bool(c.get("mlp_bias", False)),
        norms_per_layer=4 if gemma3 else 2, qk_norm=gemma3 or bool(c.get("qk_norm", False)),
        max_position=c.get("max_position_embeddings", 8192),
        sliding_window=int(c.get("sliding_window") or 0),
        global_every=int(c.get("sliding_window_pattern", 6 if gemma3 else 0) or 0))
