"""Float reference of a llama2.c-style Llama decode step (RMSNorm, RoPE, GQA, SwiGLU) with a KV cache.

``load_checkpoint`` reads a llama2.c ``.pt`` checkpoint (``stories260K.pt``).  ``FloatModel.step`` is a numpy float64
decode step; ``torch_reference`` is an independent, straightforward torch implementation (llama2.c model.py logic,
full-sequence forward) used to validate it.  Also tokenizer / TinyStories data helpers.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Config:
    dim: int = 64
    n_layers: int = 5
    n_heads: int = 8
    n_kv_heads: int = 4
    vocab_size: int = 512
    hidden_dim: int = 172
    max_seq_len: int = 512
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    head_dim_override: int = 0          # 0: dim // n_heads (llama2.c); non-zero for Llama-3 style n_heads*head_dim != dim

    @property
    def head_dim(self):
        return self.head_dim_override or self.dim // self.n_heads

    @property
    def kv_dim(self):
        return self.n_kv_heads * self.head_dim


def load_checkpoint(path):
    """-> (Config, weights dict of float64 numpy arrays). Keys: tok_emb, output, norm, and per layer
    wq,wk,wv,wo,w1,w2,w3,attn_norm,ffn_norm as ``layers[l][name]``."""
    import torch
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    a = ck["model_args"]
    sd = {k.replace("_orig_mod.", ""): v.double().numpy() for k, v in ck["model"].items()}
    hidden = sd["layers.0.feed_forward.w1.weight"].shape[0]
    cfg = Config(dim=a["dim"], n_layers=a["n_layers"], n_heads=a["n_heads"], n_kv_heads=a["n_kv_heads"],
                 vocab_size=a["vocab_size"], hidden_dim=hidden, max_seq_len=a["max_seq_len"])
    layers = []
    for l in range(cfg.n_layers):
        p = f"layers.{l}."
        layers.append(dict(
            wq=sd[p + "attention.wq.weight"], wk=sd[p + "attention.wk.weight"], wv=sd[p + "attention.wv.weight"],
            wo=sd[p + "attention.wo.weight"], w1=sd[p + "feed_forward.w1.weight"],
            w2=sd[p + "feed_forward.w2.weight"], w3=sd[p + "feed_forward.w3.weight"],
            attn_norm=sd[p + "attention_norm.weight"], ffn_norm=sd[p + "ffn_norm.weight"]))
    w = dict(tok_emb=sd["tok_embeddings.weight"], output=sd["output.weight"], norm=sd["norm.weight"], layers=layers)
    return cfg, w


def load_hf_llama(path):
    """HuggingFace Llama-architecture checkpoint directory (config.json + model.safetensors) -> (Config, weights).

    Mapping: gate_proj = w1, up_proj = w3, down_proj = w2; tied embeddings reuse the embedding as LM head.
    HF applies RoPE as rotate-half (pairs (i, i + head_dim/2)); the core uses interleaved pairs (2i, 2i+1), so the rows
    of wq / wk are permuted within every head (q.k is invariant under the same permutation of q and k)."""
    import json
    from safetensors import safe_open
    d = Path(path)
    hf = json.loads((d / "config.json").read_text())
    nh, nkv = hf["num_attention_heads"], hf["num_key_value_heads"]
    hd = hf.get("head_dim") or hf["hidden_size"] // nh
    cfg = Config(dim=hf["hidden_size"], n_layers=hf["num_hidden_layers"], n_heads=nh, n_kv_heads=nkv,
                 vocab_size=hf["vocab_size"], hidden_dim=hf["intermediate_size"],
                 max_seq_len=hf.get("max_position_embeddings", 2048), norm_eps=hf.get("rms_norm_eps", 1e-5),
                 rope_theta=float(hf.get("rope_theta", 10000.0)), head_dim_override=hd if hd * nh != hf["hidden_size"] else 0)
    perm = np.empty(hd, dtype=np.int64)
    perm[0::2], perm[1::2] = np.arange(hd // 2), np.arange(hd // 2) + hd // 2

    def unrot(wm, heads):
        return wm.reshape(heads, hd, -1)[:, perm, :].reshape(heads * hd, -1)

    layers = []
    with safe_open(str(d / "model.safetensors"), framework="pt") as f:
        g = lambda k: f.get_tensor(k).double().numpy()
        for l in range(cfg.n_layers):
            p = f"model.layers.{l}."
            layers.append(dict(
                wq=unrot(g(p + "self_attn.q_proj.weight"), nh), wk=unrot(g(p + "self_attn.k_proj.weight"), nkv),
                wv=g(p + "self_attn.v_proj.weight"), wo=g(p + "self_attn.o_proj.weight"),
                w1=g(p + "mlp.gate_proj.weight"), w3=g(p + "mlp.up_proj.weight"), w2=g(p + "mlp.down_proj.weight"),
                attn_norm=g(p + "input_layernorm.weight"), ffn_norm=g(p + "post_attention_layernorm.weight")))
        emb = g("model.embed_tokens.weight")
        keys = set(f.keys())
        out = g("lm_head.weight") if "lm_head.weight" in keys else emb
        w = dict(tok_emb=emb, output=out, norm=g("model.norm.weight"), layers=layers)
    return cfg, w


def rope_tables(cfg: Config, n_pos: int | None = None):
    """cos/sin [pos, head_dim/2] (llama2.c: interleaved pairs (2i, 2i+1), freq = theta^(-2i/head_dim))."""
    n_pos = n_pos or cfg.max_seq_len
    hd = cfg.head_dim
    freq = 1.0 / cfg.rope_theta ** (np.arange(0, hd, 2) / hd)
    ang = np.arange(n_pos)[:, None] * freq[None, :]
    return np.cos(ang), np.sin(ang)


def rms_norm(x, eps):
    return x / np.sqrt(np.mean(x * x) + eps)


def silu(x):
    return x / (1.0 + np.exp(-x))


class FloatModel:
    """Numpy float64 decode step. Optional hooks: ``trace`` dict receives named intermediates per step."""

    def __init__(self, cfg: Config, w: dict):
        self.cfg, self.w = cfg, w
        self.cos, self.sin = rope_tables(cfg)

    def new_cache(self):
        c = self.cfg
        return dict(k=np.zeros((c.n_layers, c.max_seq_len, c.n_kv_heads, c.head_dim)),
                    v=np.zeros((c.n_layers, c.max_seq_len, c.n_kv_heads, c.head_dim)))

    def rope(self, x, pos):
        """x [..., head_dim] with interleaved pairs."""
        c, s = self.cos[pos], self.sin[pos]
        xe, xo = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = xe * c - xo * s
        out[..., 1::2] = xe * s + xo * c
        return out

    def step(self, token, pos, cache, trace=None):
        cfg, w = self.cfg, self.w
        nh, nkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        rep = nh // nkv
        tr = trace if trace is not None else {}
        x = w["tok_emb"][token].copy()
        for l, L in enumerate(w["layers"]):
            y0 = rms_norm(x, cfg.norm_eps)
            tr[f"l{l}.attn_in"] = y0                       # normalised (gain not applied)
            h = y0 * L["attn_norm"]
            q = (L["wq"] @ h).reshape(nh, hd)
            k = (L["wk"] @ h).reshape(nkv, hd)
            v = (L["wv"] @ h).reshape(nkv, hd)
            tr[f"l{l}.q"], tr[f"l{l}.k"], tr[f"l{l}.v"] = q.copy(), k.copy(), v.copy()
            q, k = self.rope(q, pos), self.rope(k, pos)
            tr[f"l{l}.qr"], tr[f"l{l}.kr"] = q.copy(), k.copy()
            cache["k"][l, pos], cache["v"][l, pos] = k, v
            K, V = cache["k"][l, :pos + 1], cache["v"][l, :pos + 1]       # [t, nkv, hd]
            o = np.zeros((nh, hd))
            for hh in range(nh):
                kv = hh // rep
                sc = K[:, kv] @ q[hh] / np.sqrt(hd)
                p = np.exp(sc - sc.max())
                p /= p.sum()
                o[hh] = p @ V[:, kv]
            tr[f"l{l}.attn_o"] = o.reshape(-1).copy()
            ao = L["wo"] @ o.reshape(-1)
            x = x + ao
            tr[f"l{l}.res_attn"] = x.copy()
            y0 = rms_norm(x, cfg.norm_eps)
            tr[f"l{l}.ffn_in"] = y0
            h = y0 * L["ffn_norm"]
            h1, h3 = L["w1"] @ h, L["w3"] @ h
            tr[f"l{l}.h1"], tr[f"l{l}.h3"] = h1, h3
            g = silu(h1) * h3
            tr[f"l{l}.gate"] = g
            x = x + L["w2"] @ g
            tr[f"l{l}.res_ffn"] = x.copy()
        y0 = rms_norm(x, cfg.norm_eps)
        tr["head_in"] = y0
        logits = w["output"] @ (y0 * w["norm"])
        return logits

    def forward_seq(self, ids, trace=None, logits=True):
        """Teacher-forced forward of a whole sequence (positions 0..T-1, causal), same math as ``step`` but batched
        over positions (BLAS matmuls).  ``trace`` receives the ``step`` intermediates with a leading [T] axis.
        Returns logits [T, vocab] (or None if ``logits`` is False)."""
        cfg, w = self.cfg, self.w
        nh, nkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        rep = nh // nkv
        T = len(ids)
        tr = trace if trace is not None else {}
        cos, sin = self.cos[:T], self.sin[:T]                         # [T, hd/2]
        mask = np.triu(np.full((T, T), -np.inf), 1)

        def rope(x):                                                  # [T, heads, hd]
            xe, xo = x[..., 0::2], x[..., 1::2]
            c, s = cos[:, None, :], sin[:, None, :]
            out = np.empty_like(x)
            out[..., 0::2] = xe * c - xo * s
            out[..., 1::2] = xe * s + xo * c
            return out

        def rms(x):
            return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + cfg.norm_eps)

        x = w["tok_emb"][np.asarray(ids)].copy()
        for l, L in enumerate(w["layers"]):
            y0 = rms(x)
            tr[f"l{l}.attn_in"] = y0
            h = y0 * L["attn_norm"]
            q = (h @ L["wq"].T).reshape(T, nh, hd)
            k = (h @ L["wk"].T).reshape(T, nkv, hd)
            v = (h @ L["wv"].T).reshape(T, nkv, hd)
            tr[f"l{l}.q"], tr[f"l{l}.k"], tr[f"l{l}.v"] = q, k, v
            q, k = rope(q), rope(k)
            tr[f"l{l}.qr"], tr[f"l{l}.kr"] = q, k
            o = np.empty((T, nh, hd))
            for hh in range(nh):
                kv = hh // rep
                sc = q[:, hh] @ k[:, kv].T / np.sqrt(hd) + mask
                p = np.exp(sc - sc.max(1, keepdims=True))
                p /= p.sum(1, keepdims=True)
                o[:, hh] = p @ v[:, kv]
            o = o.reshape(T, -1)
            tr[f"l{l}.attn_o"] = o
            x = x + o @ L["wo"].T
            tr[f"l{l}.res_attn"] = x
            y0 = rms(x)
            tr[f"l{l}.ffn_in"] = y0
            h = y0 * L["ffn_norm"]
            h1, h3 = h @ L["w1"].T, h @ L["w3"].T
            tr[f"l{l}.h1"], tr[f"l{l}.h3"] = h1, h3
            g = silu(h1) * h3
            tr[f"l{l}.gate"] = g
            x = x + g @ L["w2"].T
            tr[f"l{l}.res_ffn"] = x
        y0 = rms(x)
        tr["head_in"] = y0
        return (y0 * w["norm"]) @ w["output"].T if logits else None


# ------------------------------------------------------------------------- torch reference (validation)
def torch_reference(cfg: Config, w: dict, tokens):
    """Full-sequence torch forward in float64 (llama2.c model.py logic: causal softmax attention, repeat_kv).
    Returns logits [T, vocab]."""
    import torch
    T = len(tokens)
    t = lambda a: torch.as_tensor(a, dtype=torch.float64)
    nh, nkv, hd = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    freqs = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2).double() / hd))
    ang = torch.outer(torch.arange(T).double(), freqs)
    fc, fs = torch.cos(ang), torch.sin(ang)

    def rms(x, g):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg.norm_eps) * g

    def rot(x):                                     # x [T, heads, hd]
        xr = x.reshape(*x.shape[:-1], hd // 2, 2)
        xr_, xi_ = xr[..., 0], xr[..., 1]
        c, s = fc[:, None, :], fs[:, None, :]
        return torch.stack([xr_ * c - xi_ * s, xr_ * s + xi_ * c], -1).flatten(-2)

    x = t(w["tok_emb"])[torch.as_tensor(tokens)]
    mask = torch.triu(torch.full((T, T), float("-inf"), dtype=torch.float64), 1)
    for L in w["layers"]:
        h = rms(x, t(L["attn_norm"]))
        q = (h @ t(L["wq"]).T).view(T, nh, hd)
        k = (h @ t(L["wk"]).T).view(T, nkv, hd)
        v = (h @ t(L["wv"]).T).view(T, nkv, hd)
        q, k = rot(q), rot(k)
        k = k.repeat_interleave(nh // nkv, dim=1)
        v = v.repeat_interleave(nh // nkv, dim=1)
        q, k, v = (a.transpose(0, 1) for a in (q, k, v))        # [nh, T, hd]
        sc = q @ k.transpose(1, 2) / hd ** 0.5 + mask
        o = (torch.softmax(sc, -1) @ v).transpose(0, 1).reshape(T, -1)
        x = x + o @ t(L["wo"]).T
        h = rms(x, t(L["ffn_norm"]))
        x = x + (torch.nn.functional.silu(h @ t(L["w1"]).T) * (h @ t(L["w3"]).T)) @ t(L["w2"]).T
    return (rms(x, t(w["norm"])) @ t(w["output"]).T).numpy()


# ------------------------------------------------------------------------- tokenizer / data
class HFTokenizer:
    """Minimal sentencepiece-like adapter around a HuggingFace ``tokenizer.json`` (bos = eos = id of the config)."""

    def __init__(self, path, bos=0):
        from tokenizers import Tokenizer
        self.tk, self.bos = Tokenizer.from_file(str(path)), bos

    def bos_id(self):
        return self.bos

    def eos_id(self):
        return self.bos

    def encode(self, text):
        return self.tk.encode(text).ids

    def decode(self, ids):
        return self.tk.decode(list(ids))


def load_tokenizer(path):
    if str(path).endswith(".json"):
        return HFTokenizer(path)
    import sentencepiece as spm
    return spm.SentencePieceProcessor(model_file=str(path))


def read_stories(path, max_stories=None):
    """TinyStories text file -> list of story strings (separated by <|endoftext|>)."""
    txt = Path(path).read_text(encoding="utf-8", errors="ignore")
    out = [s.strip() for s in txt.split("<|endoftext|>") if s.strip()]
    return out[:max_stories] if max_stories else out


def tokenize_story(sp, story, max_len=None):
    ids = [sp.bos_id()] + sp.encode(story)
    return ids[:max_len] if max_len else ids


def decode_tokens(sp, ids):
    return sp.decode([int(i) for i in ids if int(i) not in (sp.bos_id(), sp.eos_id())])


# ------------------------------------------------------------------------- synthetic models (tests / bring-up)
def random_weights(cfg: Config, seed=0):
    """Random Llama-style weights (float64) with the structure of ``load_checkpoint``'s output; used for tests of the
    parameterised core on shapes (GQA, head_dim != 8, dim not a power of two) for which no checkpoint exists."""
    rng = np.random.default_rng(seed)
    d, hd, nh, nkv, hid = cfg.dim, cfg.head_dim, cfg.n_heads, cfg.n_kv_heads, cfg.hidden_dim
    mat = lambda r, c: rng.normal(size=(r, c)) / np.sqrt(c)
    layers = [dict(wq=mat(nh * hd, d), wk=mat(nkv * hd, d), wv=mat(nkv * hd, d), wo=mat(d, nh * hd), w1=mat(hid, d),
                   w2=mat(d, hid), w3=mat(hid, d), attn_norm=1 + 0.2 * rng.normal(size=d),
                   ffn_norm=1 + 0.2 * rng.normal(size=d)) for _ in range(cfg.n_layers)]
    emb = rng.normal(size=(cfg.vocab_size, d)) * 0.8
    return dict(tok_emb=emb, output=emb.copy(), norm=1 + 0.2 * rng.normal(size=d), layers=layers)
