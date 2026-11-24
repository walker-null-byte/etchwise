"""End-to-end compile: float checkpoint -> calibration -> ECSQ quantization -> scales -> program (+ shift calibration
against the integer golden model)."""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import quantize as Q
from .golden import GoldenCore
from .model import FloatModel, load_checkpoint, load_tokenizer, read_stories, tokenize_story
from .program import Scales, build_program, derive_scales, site_list, Program


@dataclass
class Compiled:
    cfg: object
    w: dict
    qm: Q.QModel
    prog: Program
    scales: Scales
    stats: dict
    data: dict          # calibration / held-out token sequences


def default_paths(model_path):
    d = Path(model_path).parent
    return d / "tok512.model", d / "TinyStoriesV2-GPT4-valid.txt"


def load_data(model_path, n_cal=150, n_held=40, max_len=256, held_len=200, held_offset=1000, tok=None, data=None):
    tp, dp = default_paths(model_path)
    sp = load_tokenizer(tok or tp)
    st = read_stories(data or dp, held_offset + n_held + 5)
    cal = [tokenize_story(sp, s, max_len) for s in st[:n_cal]]
    held = [tokenize_story(sp, s, held_len) for s in st[held_offset:held_offset + n_held]]
    return dict(sp=sp, cal=cal, held=held, stories=st)


def calibrate_shifts(cfg, qm, sc, seqs, ctx, iters=3, margin=1.15, verbose=False):
    """Pick the QUANT shift of every rotation site so the rotated int vector fits int8 (max over calibration),
    iterating because later sites see earlier quantisation."""
    sites = site_list(cfg)
    qsh = {s: 6 for s in sites}
    for it in range(iters):
        prog = build_program(cfg, qm, sc, qsh, ctx)
        rec = {}
        core = GoldenCore(prog, qm, instrument=rec)
        for ids in seqs:
            core.reset_cache()
            for pos, t in enumerate(ids[:ctx]):
                core.step(t, pos)
        new = dict(qsh)
        for idx, ins in enumerate(prog.instrs):
            if ins["op"] == "QUANT":
                mx = max(rec[idx])
                new[ins["_site"]] = max(1, math.ceil(math.log2(max(mx, 1) * margin / 127.0)))
        if verbose:
            print("qsh iter", it, new)
        if new == qsh:
            break
        qsh = new
    return qsh


def compile_model(model_path, alpha=0.55, ctx=256, cache=None, n_cal=150, n_shift_cal=12, verbose=True,
                  gptq=True, seed=0, margin=1.1):
    cfg, w = load_checkpoint(model_path)
    data = load_data(model_path, n_cal=n_cal)
    fm = FloatModel(cfg, w)
    cache = Path(cache) if cache else None
    if cache and cache.exists():
        H, stats = pickle.loads(cache.read_bytes())
        if verbose:
            print(f"loaded calibration from {cache}")
    else:
        if verbose:
            print(f"collecting Hessians / ranges on {sum(len(s) for s in data['cal'])} calibration tokens ...")
        H, stats = Q.collect_hessians(fm, data["cal"])
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(pickle.dumps((H, stats)))
    sc = derive_scales(cfg, stats, margin)
    o_scale = [sc.o_scale(l, cfg) for l in range(cfg.n_layers)]
    qm = Q.quantize_model(cfg, w, H, alpha=alpha, seed=seed, gptq=gptq, o_scale=o_scale)
    qsh = calibrate_shifts(cfg, qm, sc, data["cal"][:n_shift_cal], ctx, verbose=verbose)
    prog = build_program(cfg, qm, sc, qsh, ctx)
    return Compiled(cfg, w, qm, prog, sc, stats, data)
