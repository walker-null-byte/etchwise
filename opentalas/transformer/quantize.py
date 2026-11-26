"""ECSQ quantization of a llama2.c-style model (all block linears + LM head), calibrated on TinyStories text.

Per matmul input site (one random rotation shared by tensors that read the same vector):
  attn   : wq, wk, wv    (input = RMSNorm output, gain folded into the columns)
  o      : wo            (input = concatenated attention heads)
  ffn    : w1, w3        (input = RMSNorm output, gain folded)
  down   : w2            (input = SwiGLU gate, zero-padded to a multiple of the rotation block, e.g. 172 -> 192)
  head   : LM head       (input = final RMSNorm output, gain folded)
Pipeline per tensor:  W' = W diag(gain)  ->  pad columns to a multiple of 64  ->  W' R  (randomized block Hadamard,
block ``rot``, default 64)  ->  per-row step Delta_r = alpha*std (E4M3 relative to an fp32 tensor scale)  ->  GPTQ on the uniform grid
with the rotated Hessian  ->  integer codes q (|q| <= qmax), entropy-coded with ONE canonical Huffman code shared by all
tensors (so the hardware has a single decoder table).  The embedding table is stored 8-bit per row (single-row lookup).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .. import ecsq
from ..formats import e4m3_encode, e4m3_decode
from .model import Config, FloatModel, rms_norm, silu

ROT_BLOCK = 64          # default rotation block (power of two); configurable per model via ``rot``


def pad_to(n, m=ROT_BLOCK):
    return -(-n // m) * m


# --------------------------------------------------------------------------------------- tensor containers
@dataclass
class QTensor:
    name: str
    site: str                 # rotation site key
    codes: np.ndarray         # int64 [rows, K_pad]
    step_bytes: np.ndarray    # uint8 E4M3 per row
    g: float                  # fp32 tensor scale; step_r = e4m3(byte_r) * g
    rows: int
    K: int                    # padded input dim

    @property
    def steps(self):
        return e4m3_decode(self.step_bytes) * self.g


@dataclass
class QModel:
    cfg: Config
    tensors: dict                    # name -> QTensor (names: l{L}.wq ... , 'head')
    rot_signs: dict                  # site -> float array +-1 [K_pad]
    emb_q: np.ndarray                # int8 [vocab, dim]
    emb_step: np.ndarray             # float64 [vocab]
    alpha: float
    qmax: int
    code: object = None              # arch.lanes.HuffCode (shared)
    o_scale: object = None           # [layers][q_dim] integer units per real unit of attention output (folded into wo)
    info: dict = field(default_factory=dict)
    rot: int = ROT_BLOCK             # rotation block size (all inputs are zero padded to a multiple of it)

    # ---------------------------------------------------------------- float views
    def rotation(self, site):
        n = len(self.rot_signs[site])
        R = ecsq.RandomizedHadamard(n, seed=0, max_block=self.rot)
        R.signs = self.rot_signs[site]
        return R

    def dequant_weight(self, name):
        """Dequantized weight in the original (unrotated, gain-folded) domain, padded columns kept."""
        t = self.tensors[name]
        return self.rotation(t.site).apply_t(t.codes * t.steps[:, None])

    def float_weights(self):
        """Weights dict for ``FloatModel`` (norm gains = 1: they are folded into the linears)."""
        cfg = self.cfg
        one = np.ones(cfg.dim)
        layers = []
        for l in range(cfg.n_layers):
            d = {}
            for n in ("wq", "wk", "wv", "wo", "w1", "w3"):
                d[n] = self.dequant_weight(f"l{l}.{n}")[:, :(cfg.n_heads * cfg.head_dim if n == "wo" else cfg.dim)]
            if self.o_scale is not None:
                d["wo"] = d["wo"] * np.asarray(self.o_scale[l])[None, :]
            d["w2"] = self.dequant_weight(f"l{l}.w2")[:, :cfg.hidden_dim]
            d["attn_norm"], d["ffn_norm"] = one, one
            layers.append(d)
        return dict(tok_emb=self.emb_q * self.emb_step[:, None], output=self.dequant_weight("head")[:, :cfg.dim], norm=one,
                    layers=layers)


# --------------------------------------------------------------------------------------- calibration
def collect_hessians(model: FloatModel, seqs, rot=ROT_BLOCK, chunk=1024):
    """Sum of x x^T of every linear input (hardware-domain vectors: gain-free normalised activations, attention
    output, SwiGLU gate; each zero padded to a multiple of ``rot``) over calibration sequences, plus float-intermediate
    maxima. Vectors are buffered and accumulated with BLAS in chunks.  Returns (H dict site -> [K,K], stats dict)."""
    cfg = model.cfg
    nl, nh, nkv, hd = cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
    Kd, Kq, Kh = pad_to(cfg.dim, rot), pad_to(nh * hd, rot), pad_to(cfg.hidden_dim, rot)
    H, buf, n_tok = {}, {}, 0
    st = dict(qr=np.zeros(nl), kr=np.zeros((nl, nkv)), v=np.zeros((nl, nkv)), o=np.zeros((nl, nh)),
              h1=np.zeros(nl), h3=np.zeros(nl), gate=np.zeros(nl), res=0.0, logits=0.0)

    def flush(site):
        X = np.array(buf.pop(site))
        H[site] = H.get(site, 0) + X.T @ X

    def add(site, v, K):
        b = buf.setdefault(site, [])
        b.append(np.pad(v, (0, K - len(v))))
        if len(b) >= chunk:
            flush(site)

    for ids in seqs:
        cache = model.new_cache()
        for pos, t in enumerate(ids):
            tr = {}
            lg = model.step(t, pos, cache, tr)
            st["logits"] = max(st["logits"], float(np.abs(lg).max()))
            st["res"] = max(st["res"], float(np.abs(model.w["tok_emb"][t]).max()))
            for l in range(nl):
                add(f"l{l}.attn", tr[f"l{l}.attn_in"], Kd)
                add(f"l{l}.o", tr[f"l{l}.attn_o"], Kq)
                add(f"l{l}.ffn", tr[f"l{l}.ffn_in"], Kd)
                add(f"l{l}.down", tr[f"l{l}.gate"], Kh)
                st["qr"][l] = max(st["qr"][l], np.abs(tr[f"l{l}.qr"]).max())
                st["kr"][l] = np.maximum(st["kr"][l], np.abs(tr[f"l{l}.kr"]).max(1))
                st["v"][l] = np.maximum(st["v"][l], np.abs(tr[f"l{l}.v"]).max(1))
                st["o"][l] = np.maximum(st["o"][l], np.abs(tr[f"l{l}.attn_o"].reshape(nh, hd)).max(1))
                for k in ("h1", "h3", "gate"):
                    st[k][l] = max(st[k][l], np.abs(tr[f"l{l}.{k}"]).max())
                for k in ("res_attn", "res_ffn"):
                    st["res"] = max(st["res"], float(np.abs(tr[f"l{l}.{k}"]).max()))
            add("head", tr["head_in"], Kd)
            n_tok += 1
    for site in list(buf):
        if buf[site]:
            flush(site)
    st["n_tok"] = n_tok
    return {k: v / n_tok for k, v in H.items()}, st


def _rows_gptq(W, Hrot, steps, qmax):
    import torch
    Wt = torch.as_tensor(W, dtype=torch.float32)
    Ht = torch.as_tensor(Hrot, dtype=torch.float32)
    Q = ecsq.gptq(Wt, Ht, ecsq.UniformGrid(steps, qmax), blocksize=64, percdamp=0.01, act_order=True)
    return np.rint(Q.double().numpy() / steps[:, None]).astype(np.int64)


def quantize_model(cfg: Config, w: dict, H: dict, alpha=0.55, qmax=31, seed=0, gptq=True, lmax=12,
                   o_scale=None, rot=ROT_BLOCK) -> QModel:
    """ECSQ-quantize every block linear and the LM head. ``H``: Hessians from ``collect_hessians`` (or None -> RTN).
    ``o_scale[l]`` (q_dim-vector): integer units per real unit of the attention-output vector fed to wo (the per-head
    V scale); the inverse is folded into wo's columns like the norm gains."""
    tensors, rot_signs = {}, {}

    def site_rot(site, K):
        if site not in rot_signs:
            sd = (hash_seed(site) + seed) & 0x7FFFFFFF
            rot_signs[site] = ecsq.RandomizedHadamard(K, seed=sd, max_block=rot).signs
        R = ecsq.RandomizedHadamard(K, seed=0, max_block=rot)
        R.signs = rot_signs[site]
        return R

    def do(name, W, gain, site, Hs=None):
        Wf = W * gain[None, :]
        K = pad_to(W.shape[1], rot)
        Wp = np.pad(Wf, ((0, 0), (0, K - W.shape[1])))
        R = site_rot(site, K)
        Wr = R.apply(Wp)
        steps, g = ecsq.row_steps(Wr, alpha)
        if gptq and H is not None:
            Hs_ = None if Hs is None else np.pad(np.asarray(Hs, dtype=np.float64), (0, K - len(Hs)), constant_values=1.0)
            Hh = H[site] if Hs is None else H[site] * np.outer(Hs_, Hs_)
            codes = _rows_gptq(Wr, R.rotate_hessian(Hh), steps, qmax)
        else:
            codes = ecsq.ecsq_rtn(Wr, steps, qmax)
        tensors[name] = QTensor(name, site, codes, e4m3_encode(steps / g), g, W.shape[0], K)

    for l, L in enumerate(w["layers"]):
        for n in ("wq", "wk", "wv"):
            do(f"l{l}.{n}", L[n], L["attn_norm"], f"l{l}.attn")
        c = np.ones(L["wo"].shape[1]) if o_scale is None else np.asarray(o_scale[l], dtype=np.float64)
        do(f"l{l}.wo", L["wo"], 1.0 / c, f"l{l}.o", Hs=c)
        for n in ("w1", "w3"):
            do(f"l{l}.{n}", L[n], L["ffn_norm"], f"l{l}.ffn")
        do(f"l{l}.w2", L["w2"], np.ones(L["w2"].shape[1]), f"l{l}.down")
    do("head", w["output"], w["norm"], "head")
    # steps are re-derived from the E4M3 bytes: re-round codes onto the *stored* steps happens inside row_steps already
    E = w["tok_emb"]
    est = np.abs(E).max(1) / 127.0
    est = np.where(est > 0, est, 1.0)
    emb_q = np.clip(np.rint(E / est[:, None]), -127, 127).astype(np.int64)
    qm = QModel(cfg, tensors, rot_signs, emb_q, est, alpha, qmax, o_scale=o_scale, rot=rot)
    qm.code = build_shared_code(qm, lmax)
    return qm


def hash_seed(s: str) -> int:
    h = 1469598103
    for ch in s.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


# --------------------------------------------------------------------------------------- Huffman
def build_shared_code(qm: QModel, lmax=12, qbits=6):
    """One canonical Huffman code (shared by all tensors) from the global histogram; returns lanes.HuffCode."""
    from ..arch import lanes
    allc = np.concatenate([t.codes.ravel() for t in qm.tensors.values()])
    qmin, qmx = int(allc.min()), int(allc.max())
    counts = np.bincount(allc - qmin, minlength=qmx - qmin + 1)
    probs = {int(qmin + i): float(c) / counts.sum() for i, c in enumerate(counts) if c > 0}
    if len(probs) < 2:
        probs = {0: 0.5, 1: 0.5}
    return lanes.build_code(probs, lmax=lmax, qbits=qbits)


def bit_budget(qm: QModel):
    """Bits per weight of the block linears + LM head: global-code Huffman payload, per-tensor-code Huffman payload
    (lower bound for per-tensor tables), Shannon entropy; plus 8 bits/row steps and 32 bit/tensor scale."""
    code = qm.code
    out = {}
    tot_n = tot_g = tot_t = tot_h = tot_s = 0
    for n, t in qm.tensors.items():
        c = t.codes
        glob = sum(code.enc[int(v)][1] for v in c.ravel())
        st = ecsq.code_stats(c, rows=t.rows)
        out[n] = dict(n=c.size, bpw_global=glob / c.size, bpw_tensor=st.huffman, entropy=st.entropy)
        tot_n += c.size
        tot_g += glob
        tot_t += st.huffman * c.size
        tot_h += st.entropy * c.size
        tot_s += 8 * t.rows + 32
    out["_total"] = dict(n=tot_n, bpw_global=tot_g / tot_n, bpw_tensor=tot_t / tot_n, entropy=tot_h / tot_n,
                         bpw_global_with_scales=(tot_g + tot_s) / tot_n, scale_bits=tot_s,
                         payload_bits=tot_g)
    return out
