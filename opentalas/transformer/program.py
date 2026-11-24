"""Compiler back end: quantized model + calibration scales -> microcode program, ROM images, weight bitstreams.

Program = list of ops executed in order by the sequencer (see golden.py for the semantics).  Every MV (matvec) op
streams the next rows of the weight ROM; the stream order is therefore the program order of the MV ops.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..arch import lanes
from . import luts
from .golden import PB
from .model import Config
from .quantize import QModel, HID_PAD

OPS = ["HALT", "RESET", "EMBED", "NORM", "FWHT", "QUANT", "MV", "ROPE", "ATTN", "SILU", "ADD"]
OPCODE = {n: i for i, n in enumerate(OPS)}
OP_BITS = 4
FIELDS = {
    "HALT": [], "RESET": [],
    "EMBED": [("SH", 5)],
    "NORM": [("dst", 10), ("eps", 16)],
    "FWHT": [("base", 10), ("nblk", 2), ("sbase", 13)],
    "QUANT": [("src", 10), ("n", 8), ("sh", 5)],
    "MV": [("K", 8), ("rows", 10), ("dsel", 2), ("dbase", 16), ("ob", 6), ("Mt", 16), ("SH", 6)],
    "ROPE": [("src", 10), ("npairs", 6), ("sh", 5), ("dsel", 1), ("dbase", 16)],
    "ATTN": [("qaddr", 10), ("kbase", 16), ("saddr", 10), ("oaddr", 10), ("Ma", 16), ("Sa", 6), ("shO", 5)],
    "SILU": [("h1", 10), ("h3", 10), ("dst", 10), ("nvalid", 8), ("ntotal", 8), ("shg", 5)],
    "ADD": [("src", 10)],
}
UW = OP_BITS + max(sum(w for _, w in f) for f in FIELDS.values())

# scratch (T) memory map
T_A, T_Q, T_K, T_O, T_H1, T_H3, T_OUT, T_S = 0, 192, 256, 288, 352, 524, 696, 768
T_DEPTH = 1024
XQ_DEPTH = 192
FRAC_Q = 7


def encode_instr(ins) -> int:
    w = OPCODE[ins["op"]]
    pos = OP_BITS
    for name, width in FIELDS[ins["op"]]:
        v = int(ins[name])
        assert 0 <= v < (1 << width), f"{ins['op']}.{name}={v} does not fit {width} bits"
        w |= v << pos
        pos += width
    return w


def site_list(cfg: Config):
    return [f"l{l}.{s}" for l in range(cfg.n_layers) for s in ("attn", "o", "ffn", "down")] + ["head"]


# ---------------------------------------------------------------------------------------------------- scales
@dataclass
class Scales:
    """Calibrated real <-> integer scale factors (integer units per real unit)."""
    res_frac: int
    margin: float
    sq8: list              # [layer]
    sk8: list              # [layer][kvh]
    sv8: list              # [layer][kvh]
    s3: list               # [layer] h3 scale
    shg: list              # [layer] gate shift
    shO: int = 3
    shq: int = 6
    shk: int = 6
    logit_scale: float = 4096.0

    def o_scale(self, l, cfg):
        """per-column integer units per real unit of the attention output (per head, 8 columns each)."""
        c = 255.0 * np.asarray(self.sv8[l]) / 2.0 ** self.shO     # per kv head
        rep = cfg.n_heads // cfg.n_kv_heads
        return np.repeat(np.repeat(c, rep), cfg.head_dim)


def derive_scales(cfg: Config, st: dict, margin=1.1) -> Scales:
    res = st["res"] * margin
    res_frac = int(min(10, math.floor(math.log2(30000.0 / res))))
    sq8 = [120.0 / (st["qr"][l] * margin) for l in range(cfg.n_layers)]
    sk8 = [list(120.0 / (np.maximum(st["kr"][l], 1e-6) * margin)) for l in range(cfg.n_layers)]
    sv8 = [list(120.0 / (np.maximum(st["v"][l], 1e-6) * margin)) for l in range(cfg.n_layers)]
    s3 = [8192.0 / (st["h3"][l] * margin) for l in range(cfg.n_layers)]
    shg = []
    for l in range(cfg.n_layers):
        g = st["gate"][l] * margin * 256.0 * s3[l]
        shg.append(max(1, math.ceil(math.log2(g / 4096.0))))
    return Scales(res_frac, margin, sq8, sk8, sv8, s3, shg)


def mv_consts(g, sO, sX):
    """Mt (u16) and SH so that y = acc * value(E4M3 byte) * g * sO / sX = acc*m4*Mt >> (SH - she)."""
    K = g * sO / sX
    SH = 24 - math.floor(math.log2(K))
    Mt = int(round(K * 2.0 ** (SH - 9)))
    if Mt >= 1 << 16:
        Mt >>= 1
        SH -= 1
    assert SH >= 15 and SH < 64 and 2 ** 14 <= Mt < 2 ** 16, (K, SH, Mt)
    return Mt, SH


# ---------------------------------------------------------------------------------------------------- program
DSEL_T, DSEL_VC, DSEL_ARG = 0, 1, 2


@dataclass
class Program:
    cfg: Config
    instrs: list
    params: dict                 # ctx, ...
    emb_m: np.ndarray            # uint16 per vocab row
    sign_neg: np.ndarray         # bool [n_sites*192]
    qm: QModel
    scales: Scales
    qsh: dict
    DSEL_T = DSEL_T
    DSEL_VC = DSEL_VC
    DSEL_ARG = DSEL_ARG

    def sign_bits(self):
        return self.sign_neg

    def mv_ops(self):
        return [(i, ins) for i, ins in enumerate(self.instrs) if ins["op"] == "MV"]

    # ------------------------------------------------------------------ ROM images
    def ucode_words(self):
        return [encode_instr(i) for i in self.instrs]

    def scale_bytes(self):
        out = []
        for _, ins in self.mv_ops():
            t = self.qm.tensors[ins["_tensor"]]
            out += [int(b) for b in t.step_bytes[ins["_r0"]:ins["_r0"] + ins["rows"]]]
        return out

    def lane_symbols(self, L):
        """Per-lane symbol sequence (list of L lists): row-major, lane w gets columns w, w+L, ..."""
        syms = [[] for _ in range(L)]
        for _, ins in self.mv_ops():
            t = self.qm.tensors[ins["_tensor"]]
            C = t.codes[ins["_r0"]:ins["_r0"] + ins["rows"], :ins["K"]]
            assert ins["K"] % L == 0
            for w in range(L):
                syms[w] += [int(v) for v in C[:, w::L].ravel()]
        return syms

    def weight_streams(self, L, F=16, pad_words=3):
        code = self.qm.code
        res = []
        for qs in self.lane_symbols(L):
            words, nbits = lanes.encode_words(code, qs, F, pad_words)
            res.append((words, nbits))
        return res

    def rom_images(self, L=4, F=16):
        """name -> dict(width, words(list of int)). Words are unsigned two's-complement patterns."""
        cfg, ctx = self.cfg, self.params["ctx"]
        cos, sin = luts.cossin_tables(ctx, cfg.head_dim)
        m16 = lambda a: [int(v) & 0xFFFF for v in a]
        roms = {
            "ucode": dict(width=UW, words=self.ucode_words()),
            "scale": dict(width=8, words=self.scale_bytes()),
            "emb": dict(width=8, words=[int(v) & 0xFF for v in self.qm.emb_q.ravel()]),
            "embm": dict(width=16, words=[int(v) for v in self.emb_m]),
            "sign": dict(width=1, words=[int(v) for v in self.sign_neg]),
            "cossin": dict(width=32, words=[((int(c) & 0xFFFF) << 16) | (int(s) & 0xFFFF)
                                            for c, s in zip(cos.ravel(), sin.ravel())]),
            "exp2": dict(width=16, words=[int(v) for v in luts.exp2_table()]),
            "recip": dict(width=16, words=[int(v) for v in luts.recip_table()]),
            "rsqrt": dict(width=17, words=[int(v) for v in luts.rsqrt_table()]),
            "silu": dict(width=16, words=m16(luts.silu_table())),
        }
        for i, (words, nbits) in enumerate(self.weight_streams(L, F)):
            roms[f"w{i}"] = dict(width=F, words=words, payload_bits=nbits)
        return roms


def build_program(cfg: Config, qm: QModel, sc: Scales, qsh: dict, ctx: int = 256) -> Program:
    """Emit the microcode for one decode step."""
    rf = sc.res_frac
    ins = []
    add = lambda op, **kw: ins.append(dict(op=op, **kw))
    sites = site_list(cfg)
    sbase = {s: i * HID_PAD for i, s in enumerate(sites)}
    sign_neg = np.zeros(len(sites) * HID_PAD, dtype=bool)
    for s in sites:
        sg = qm.rot_signs[s]
        sign_neg[sbase[s]:sbase[s] + len(sg)] = sg < 0
    eps = max(1, int(round(1e-5 * 2.0 ** (2 * rf))))
    step = qm.emb_step
    SHe = int(np.clip(math.floor(math.log2(65535.0 / (step.max() * 2 ** rf))), 1, 15))
    emb_m = np.rint(step * 2 ** rf * 2 ** SHe).astype(np.int64)
    assert emb_m.max() < 1 << 16
    hd, nh, nkv, hid = cfg.head_dim, cfg.n_heads, cfg.n_kv_heads, cfg.hidden_dim

    def sX_of(site, tscale):
        return tscale * 8.0 / 2.0 ** qsh[site]

    def mv(tname, r0, rows, sX, sO, ob, dsel, dbase):
        t = qm.tensors[tname]
        Mt, SH = mv_consts(t.g, sO, sX)
        add("MV", K=t.K, rows=rows, dsel=dsel, dbase=dbase, ob=ob, Mt=Mt, SH=SH, _tensor=tname, _r0=r0)

    def norm_block(site):
        add("NORM", dst=T_A, eps=eps)
        add("FWHT", base=T_A, nblk=1, sbase=sbase[site])
        add("QUANT", src=T_A, n=64, sh=qsh[site], _site=site)

    add("RESET")
    add("EMBED", SH=SHe)
    for l in range(cfg.n_layers):
        S = f"l{l}."
        sA = sX_of(S + "attn", 2 ** FRAC_Q)
        norm_block(S + "attn")
        sq16 = sc.sq8[l] * 2 ** sc.shq
        mv(S + "wq", 0, nh * hd, sA, sq16, 20, DSEL_T, T_Q)
        for h in range(nkv):
            mv(S + "wk", h * hd, hd, sA, sc.sk8[l][h] * 2 ** sc.shk, 20, DSEL_T, T_K + h * hd)
        for h in range(nkv):
            mv(S + "wv", h * hd, hd, sA, sc.sv8[l][h], 8, DSEL_VC, l * ctx * 32 + h * hd)
        add("ROPE", src=T_Q, npairs=nh * hd // 2, sh=sc.shq, dsel=0, dbase=T_Q)
        for h in range(nkv):
            add("ROPE", src=T_K + h * hd, npairs=hd // 2, sh=sc.shk, dsel=1, dbase=l * ctx * 32 + h * hd)
        for h in range(nh):
            kv = h // (nh // nkv)
            Ka = 256.0 * math.log2(math.e) / (math.sqrt(hd) * sc.sq8[l] * sc.sk8[l][kv])
            Sa = 14 - math.floor(math.log2(Ka))
            Ma = int(round(Ka * 2 ** Sa))
            assert Sa >= 1 and Ma < 1 << 16
            add("ATTN", qaddr=T_Q + h * hd, kbase=l * ctx * 32 + kv * hd, saddr=T_S, oaddr=T_O + h * hd,
                Ma=Ma, Sa=Sa, shO=sc.shO)
        add("FWHT", base=T_O, nblk=1, sbase=sbase[S + "o"])
        add("QUANT", src=T_O, n=64, sh=qsh[S + "o"], _site=S + "o")
        mv(S + "wo", 0, cfg.dim, sX_of(S + "o", 1.0), 2.0 ** rf, 20, DSEL_T, T_OUT)
        add("ADD", src=T_OUT)
        sF = sX_of(S + "ffn", 2 ** FRAC_Q)
        norm_block(S + "ffn")
        mv(S + "w1", 0, hid, sF, 64.0, 16, DSEL_T, T_H1)
        mv(S + "w3", 0, hid, sF, sc.s3[l], 16, DSEL_T, T_H3)
        add("SILU", h1=T_H1, h3=T_H3, dst=T_A, nvalid=hid, ntotal=HID_PAD, shg=sc.shg[l])
        add("FWHT", base=T_A, nblk=3, sbase=sbase[S + "down"])
        add("QUANT", src=T_A, n=HID_PAD, sh=qsh[S + "down"], _site=S + "down")
        cg = 256.0 * sc.s3[l] / 2.0 ** sc.shg[l]
        mv(S + "w2", 0, cfg.dim, sX_of(S + "down", cg), 2.0 ** rf, 20, DSEL_T, T_OUT)
        add("ADD", src=T_OUT)
    norm_block("head")
    mv("head", 0, cfg.vocab_size, sX_of("head", 2 ** FRAC_Q), sc.logit_scale, 24, DSEL_ARG, 0)
    add("HALT")
    return Program(cfg, ins, dict(ctx=ctx, res_frac=rf, SHe=SHe), emb_m, sign_neg, qm, sc, dict(qsh))


def quant_sites(cfg):
    return site_list(cfg)
