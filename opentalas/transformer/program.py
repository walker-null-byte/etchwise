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
from .model import Config
from .quantize import QModel

OPS = ["HALT", "RESET", "EMBED", "NORM", "FWHT", "QUANT", "MV", "ROPE", "ATTN", "SILU", "ADD"]
OPCODE = {n: i for i, n in enumerate(OPS)}
OP_BITS = 4
FRAC_Q = 7


def clog2(n):
    """Bits needed to address n items (>= 1)."""
    return max(1, math.ceil(math.log2(n))) if n > 1 else 1


def bits_for(maxval):
    """Unsigned field width that holds 0..maxval."""
    return max(1, int(maxval).bit_length())


def pad_to(n, m):
    return -(-n // m) * m


@dataclass
class Layout:
    """Everything the compiler, golden model and RTL generator derive from the model config.

    * ``rot``: rotation block (power of two, FWHT block size). Every matvec input is zero padded to a multiple of it.
    * ``res_bits`` / ``t_bits``: widths of the residual RAM and of the vector scratch RAM T (saturating).
    * T map (scratch RAM words): A (rotation / SiLU staging, max padded K) | Q | K | O | H1 | H3 | OUT | S (scores).
    * ``nsh``: RMSNorm mean shift, m = (sum x^2 >> nsh) + eps.  For dim a power of two this is exactly the mean; for
      other dims the normalised output is scaled by ``norm_c = sqrt(2^nsh / dim)`` (folded into the next matvec scale).
    """
    cfg: Config
    ctx: int
    rot: int = 64
    res_bits: int = 16
    t_bits: int = 20
    pbits: int = 8           # softmax probability width (unsigned)

    def __post_init__(self):
        c, rot = self.cfg, self.rot
        assert rot & (rot - 1) == 0 and rot >= 2
        assert c.n_heads % c.n_kv_heads == 0 and c.head_dim % 2 == 0
        self.dim, self.hid, self.nl = c.dim, c.hidden_dim, c.n_layers
        self.nh, self.nkv, self.hd, self.vocab = c.n_heads, c.n_kv_heads, c.head_dim, c.vocab_size
        self.q_dim, self.kv_dim = self.nh * self.hd, self.nkv * self.hd
        self.K_dim, self.K_q, self.K_hid = (pad_to(n, rot) for n in (self.dim, self.q_dim, self.hid))
        self.kmax = max(self.K_dim, self.K_q, self.K_hid)
        self.nsh = max(1, int(round(math.log2(self.dim))))
        self.norm_c = math.sqrt(2.0 ** self.nsh / self.dim)
        self.t_lim = (1 << (self.t_bits - 1)) - 1
        self.res_lim = (1 << (self.res_bits - 1)) - 1
        assert 8 <= self.pbits <= 16 and self.pbits < self.t_bits
        self.pmax = (1 << self.pbits) - 1
        # ---- T map
        o, al = 0, (lambda n: pad_to(n, 8))
        self.T_A = o; o += al(self.kmax)
        self.T_Q = o; o += al(self.q_dim)
        self.T_K = o; o += al(self.kv_dim)
        self.T_O = o; o += al(self.K_q)
        self.T_H1 = o; o += al(self.hid)
        self.T_H3 = o; o += al(self.hid)
        self.T_OUT = o; o += al(self.dim)
        self.T_S = o; o += al(self.ctx)
        self.t_depth = o
        self.TA = clog2(self.t_depth)
        self.kv_depth = self.nl * self.ctx * self.kv_dim
        self.KVA = clog2(self.kv_depth)
        self.TW, self.PW = clog2(self.vocab), clog2(self.ctx)
        self.sites = [f"l{l}.{s}" for l in range(self.nl) for s in ("attn", "o", "ffn", "down")] + ["head"]
        self.site_K = {s: self._site_k(s) for s in self.sites}
        self.sbase, o = {}, 0
        for s in self.sites:
            self.sbase[s] = o
            o += self.site_K[s]
        self.n_signs = o
        # ---- microcode word
        wk, wdb = bits_for(self.kmax), max(self.KVA, self.TA)
        wrows = bits_for(max(self.vocab, self.hid, self.dim, self.q_dim))
        self.fields = {
            "HALT": [], "RESET": [],
            "EMBED": [("SH", 5)],
            "NORM": [("dst", self.TA), ("eps", 16)],
            "FWHT": [("base", self.TA), ("nblk", bits_for(self.kmax // rot)), ("nvalid", wk),
                     ("sbase", bits_for(self.n_signs))],
            "QUANT": [("src", self.TA), ("n", wk), ("sh", 5), ("dyn", 1)],
            "MV": [("K", wk), ("rows", wrows), ("dsel", 2), ("dbase", wdb), ("ob", 6), ("Mt", 16), ("SH", 7)],
            "ROPE": [("src", self.TA), ("npairs", bits_for(self.q_dim // 2)), ("sh", 5), ("dsel", 1), ("dbase", wdb)],
            "ATTN": [("qaddr", self.TA), ("kbase", self.KVA), ("saddr", self.TA), ("oaddr", self.TA), ("Ma", 16),
                     ("Sa", 6), ("shO", 5)],
            "SILU": [("h1", self.TA), ("h3", self.TA), ("dst", self.TA), ("nvalid", wk), ("ntotal", wk), ("shg", 5),
                     ("dyn", 1), ("gt", 5)],
            "ADD": [("src", self.TA)],
        }
        self.UW = OP_BITS + max(sum(w for _, w in f) for f in self.fields.values())

    def _site_k(self, site):
        kind = site.split(".")[-1]
        return {"attn": self.K_dim, "ffn": self.K_dim, "head": self.K_dim, "o": self.K_q, "down": self.K_hid}[kind]

    def encode(self, ins) -> int:
        w = OPCODE[ins["op"]]
        pos = OP_BITS
        for name, width in self.fields[ins["op"]]:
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
    h3_ob: int = 16        # width of the w3 matvec output (h3)
    gt: int = 12           # gate target: |gate| < 2^gt in T (static: max over calibration; dynamic: per token)

    def o_scale(self, l, cfg):
        """per-column integer units per real unit of the attention output (per head, 8 columns each)."""
        c = 255.0 * np.asarray(self.sv8[l]) / 2.0 ** self.shO     # per kv head
        rep = cfg.n_heads // cfg.n_kv_heads
        return np.repeat(np.repeat(c, rep), cfg.head_dim)


def derive_scales(cfg: Config, st: dict, margin=1.1, res_bits=16, t_bits=20, rot=64, wide_h3=False) -> Scales:
    """``wide_h3``: h3 is a t_bits-wide matvec output at 2^(t_bits-3) per calibrated max (instead of int16 at 2^13),
    and the static gate target is set by the T headroom of the FWHT (t_bits - 2 - log2(rot) bits instead of 12)."""
    res = st["res"] * margin
    # the wo / w2 outputs (residual updates, as large as the residual itself) are written to T at the residual scale,
    # so the scale must fit both RAMs
    rb = min(res_bits, t_bits)
    res_frac = int(min(10, math.floor(math.log2(30000.0 * 2.0 ** (rb - 16) / res))))
    sq8 = [120.0 / (st["qr"][l] * margin) for l in range(cfg.n_layers)]
    sk8 = [list(120.0 / (np.maximum(st["kr"][l], 1e-6) * margin)) for l in range(cfg.n_layers)]
    sv8 = [list(120.0 / (np.maximum(st["v"][l], 1e-6) * margin)) for l in range(cfg.n_layers)]
    h3_bits, h3_ob = (t_bits - 3, t_bits) if wide_h3 else (13, 16)
    gt = t_bits - 2 - int(math.log2(rot)) if wide_h3 else 12
    s3 = [2.0 ** h3_bits / (st["h3"][l] * margin) for l in range(cfg.n_layers)]
    shg = []
    for l in range(cfg.n_layers):
        g = st["gate"][l] * margin * 256.0 * s3[l]
        shg.append(max(1, math.ceil(math.log2(g / 2.0 ** gt))))
    return Scales(res_frac, margin, sq8, sk8, sv8, s3, shg, h3_ob=h3_ob, gt=gt)


def mv_consts(g, sO, sX):
    """Mt (u16) and SH so that y = acc * value(E4M3 byte) * g * sO / sX = acc*m4*Mt >> (SH - she).

    ``sX`` is the input scale at QUANT shift 0; the hardware subtracts the shift of the QUANT that produced the input
    (register XSH: the static ``sh`` or the per-token dynamic shift), so the row shift is SH - she - XSH."""
    K = g * sO / sX
    SH = 24 - math.floor(math.log2(K))
    Mt = int(round(K * 2.0 ** (SH - 9)))
    if Mt >= 1 << 16:
        Mt >>= 1
        SH -= 1
    assert SH >= 15 and SH < 128 and 2 ** 14 <= Mt < 2 ** 16, (K, SH, Mt)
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
    lay: Layout = None
    DSEL_T = DSEL_T
    DSEL_VC = DSEL_VC
    DSEL_ARG = DSEL_ARG

    def sign_bits(self):
        return self.sign_neg

    def mv_ops(self):
        return [(i, ins) for i, ins in enumerate(self.instrs) if ins["op"] == "MV"]

    # ------------------------------------------------------------------ ROM images
    def ucode_words(self):
        return [self.lay.encode(i) for i in self.instrs]

    def scale_bytes(self):
        out = []
        for _, ins in self.mv_ops():
            t = self.qm.tensors[ins["_tensor"]]
            out += [int(b) for b in t.step_bytes[ins["_r0"]:ins["_r0"] + ins["rows"]]]
        return out

    def lane_symbols(self, L):
        """Per-lane symbol sequence (list of L lists): row-major, lane w gets columns w, w+L, ..."""
        parts = [[] for _ in range(L)]
        for _, ins in self.mv_ops():
            t = self.qm.tensors[ins["_tensor"]]
            C = t.codes[ins["_r0"]:ins["_r0"] + ins["rows"], :ins["K"]]
            assert ins["K"] % L == 0
            for w in range(L):
                parts[w].append(C[:, w::L].ravel())
        return [np.concatenate(p) if p else np.zeros(0, np.int8) for p in parts]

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
        cos, sin = luts.cossin_tables(ctx, cfg.head_dim, cfg.rope_theta)
        m16 = lambda a: [int(v) & 0xFFFF for v in a]
        roms = {
            "ucode": dict(width=self.lay.UW, words=self.ucode_words()),
            "scale": dict(width=8, words=self.scale_bytes()),
            "emb": dict(width=8, words=(self.qm.emb_q.ravel().astype(np.int64) & 0xFF)),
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


def build_program(cfg: Config, qm: QModel, sc: Scales, qsh: dict, ctx: int = 256, lay: Layout = None,
                  dyn=(), gdyn=False) -> Program:
    """Emit the microcode for one decode step.  ``dyn``: matvec input site kinds (attn, o, ffn, down, head) whose
    QUANT uses a per-token dynamic power-of-two shift (max-reduce over the vector) instead of the calibrated static
    one; for those sites ``qsh`` is the minimum shift.  ``gdyn``: the SILU gate uses a per-token dynamic shift (max of
    the products, so |gate| < 2^gt) instead of the calibrated static one.  Either way the SILU shift goes to register
    ESH, which the next QUANT adds to XSH (the matvec requant then undoes both)."""
    dyn = set(dyn)
    lay = lay or Layout(cfg, ctx, rot=qm.rot)
    assert lay.rot == qm.rot
    rf = sc.res_frac
    ins = []
    cur = [0]                                      # layer tag (_l) of the emitted ops; n_layers = final norm / head
    add = lambda op, **kw: ins.append(dict(op=op, _l=cur[0], **kw))
    sites = lay.sites
    sbase = lay.sbase
    sign_neg = np.zeros(lay.n_signs, dtype=bool)
    for s in sites:
        sg = qm.rot_signs[s]
        assert len(sg) == lay.site_K[s]
        sign_neg[sbase[s]:sbase[s] + len(sg)] = sg < 0
    # eps in the units of m = (sum x^2 >> nsh): real eps 1e-5 corresponds to 1e-5 * dim / 2^nsh
    eps_f = 1e-5 * 2.0 ** (2 * rf) * lay.dim / 2.0 ** lay.nsh
    eps = max(1, int(round(eps_f)))
    step = qm.emb_step
    SHe = int(np.clip(math.floor(math.log2(65535.0 / (step.max() * 2 ** rf))), 1, 15))
    emb_m = np.rint(step * 2 ** rf * 2 ** SHe).astype(np.int64)
    assert emb_m.max() < 1 << 16
    hd, nh, nkv, hid = lay.hd, lay.nh, lay.nkv, lay.hid
    kvd = lay.kv_dim
    sqrt_rot = math.sqrt(lay.rot)
    tq = 2 ** FRAC_Q * lay.norm_c                  # real -> integer units of the RMSNorm output
    # probabilities of pbits: O = acc >> (shO + pbits - 8) is (2^pb - 1) / (255 * 2^(pb-8)) times the 8-bit scale that
    # is folded into wo's columns (Scales.o_scale); the wo requant constant absorbs the ratio
    pb = getattr(lay, "pbits", 8)
    o_corr = ((1 << pb) - 1) / (255.0 * 2.0 ** (pb - 8))

    def sX_of(site, tscale):                       # input scale at QUANT shift 0 (the MV subtracts XSH)
        return tscale * sqrt_rot

    def mv(tname, r0, rows, sX, sO, ob, dsel, dbase):
        t = qm.tensors[tname]
        Mt, SH = mv_consts(t.g, sO, sX)
        add("MV", K=t.K, rows=rows, dsel=dsel, dbase=dbase, ob=ob, Mt=Mt, SH=SH, _tensor=tname, _r0=r0,
            _K=t.g * sO / sX)

    def norm_block(site):
        add("NORM", dst=lay.T_A, eps=eps, _eps=eps_f)
        add("FWHT", base=lay.T_A, nblk=lay.K_dim // lay.rot, nvalid=lay.dim, sbase=sbase[site])
        add("QUANT", src=lay.T_A, n=lay.K_dim, sh=qsh[site], dyn=int(site.split(".")[-1] in dyn),
            _site=site)

    add("RESET")
    add("EMBED", SH=SHe)
    for l in range(cfg.n_layers):
        cur[0] = l
        S = f"l{l}."
        sA = sX_of(S + "attn", tq)
        norm_block(S + "attn")
        sq16 = sc.sq8[l] * 2 ** sc.shq
        mv(S + "wq", 0, nh * hd, sA, sq16, 20, DSEL_T, lay.T_Q)
        for h in range(nkv):
            mv(S + "wk", h * hd, hd, sA, sc.sk8[l][h] * 2 ** sc.shk, 20, DSEL_T, lay.T_K + h * hd)
        for h in range(nkv):
            mv(S + "wv", h * hd, hd, sA, sc.sv8[l][h], 8, DSEL_VC, l * ctx * kvd + h * hd)
        add("ROPE", src=lay.T_Q, npairs=nh * hd // 2, sh=sc.shq, dsel=0, dbase=lay.T_Q)
        for h in range(nkv):
            add("ROPE", src=lay.T_K + h * hd, npairs=hd // 2, sh=sc.shk, dsel=1, dbase=l * ctx * kvd + h * hd)
        for h in range(nh):
            kv = h // (nh // nkv)
            Ka = 256.0 * math.log2(math.e) / (math.sqrt(hd) * sc.sq8[l] * sc.sk8[l][kv])
            Sa = 14 - math.floor(math.log2(Ka))
            Ma = int(round(Ka * 2 ** Sa))
            assert Sa >= 1 and Ma < 1 << 16
            add("ATTN", qaddr=lay.T_Q + h * hd, kbase=l * ctx * kvd + kv * hd, saddr=lay.T_S, oaddr=lay.T_O + h * hd,
                Ma=Ma, Sa=Sa, shO=sc.shO + pb - 8, _Ka=Ka)
        add("FWHT", base=lay.T_O, nblk=lay.K_q // lay.rot, nvalid=lay.q_dim, sbase=sbase[S + "o"])
        add("QUANT", src=lay.T_O, n=lay.K_q, sh=qsh[S + "o"], dyn=int("o" in dyn), _site=S + "o")
        mv(S + "wo", 0, cfg.dim, sX_of(S + "o", o_corr), 2.0 ** rf, lay.t_bits, DSEL_T, lay.T_OUT)
        add("ADD", src=lay.T_OUT)
        sF = sX_of(S + "ffn", tq)
        norm_block(S + "ffn")
        mv(S + "w1", 0, hid, sF, 64.0, 16, DSEL_T, lay.T_H1)
        mv(S + "w3", 0, hid, sF, sc.s3[l], getattr(sc, "h3_ob", 16), DSEL_T, lay.T_H3)
        add("SILU", h1=lay.T_H1, h3=lay.T_H3, dst=lay.T_A, nvalid=hid, ntotal=lay.K_hid,
            shg=0 if gdyn else sc.shg[l], dyn=int(gdyn), gt=getattr(sc, "gt", 12))
        add("FWHT", base=lay.T_A, nblk=lay.K_hid // lay.rot, nvalid=lay.K_hid, sbase=sbase[S + "down"])
        add("QUANT", src=lay.T_A, n=lay.K_hid, sh=qsh[S + "down"], dyn=int("down" in dyn), _site=S + "down")
        cg = 256.0 * sc.s3[l]                      # gate scale at SILU shift 0 (ESH carries the shift)
        mv(S + "w2", 0, cfg.dim, sX_of(S + "down", cg), 2.0 ** rf, lay.t_bits, DSEL_T, lay.T_OUT)
        add("ADD", src=lay.T_OUT)
    cur[0] = cfg.n_layers
    norm_block("head")
    mv("head", 0, cfg.vocab_size, sX_of("head", tq), sc.logit_scale, 24, DSEL_ARG, 0)
    add("HALT")
    return Program(cfg, ins, dict(ctx=ctx, res_frac=rf, SHe=SHe, rot=lay.rot, dyn=sorted(dyn), gdyn=bool(gdyn)), emb_m,
                   sign_neg, qm, sc,
                   dict(qsh), lay)


def quant_sites(cfg):
    return site_list(cfg)
