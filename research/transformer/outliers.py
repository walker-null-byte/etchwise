"""Outlier structure of a Llama-style model's activations (float model, teacher-forced on held-out text).

For each layer: max |residual| and the channels / token positions that carry it, the ratio of the largest token
max to the median token max (how much a static per-site scale over-provisions typical tokens), for the residual
stream and for every matvec input (normalised activations, attention output, SwiGLU gate), and K / V / q.

  python research/transformer/outliers.py --model build/smollm2 --n 8 > build/attr_smol/outliers.txt
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from opentalas.transformer.compiler import load_data
from opentalas.transformer.model import FloatModel
from research.transformer.attrib import load_weights


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="models/TinyStoriesV2-GPT4-valid.txt")
    ap.add_argument("--tok", default=None)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    cfg, w = load_weights(a.model)
    fm = FloatModel(cfg, w)
    d = load_data(a.model, n_cal=0, n_held=a.n, tok=a.tok, data=a.data)
    keys = (["res_attn", "res_ffn", "attn_in", "attn_o", "ffn_in", "gate", "h1", "h3", "kr", "v", "qr"])
    acc = {}                                   # (layer, key) -> list of [T, C] arrays
    for ids in d["held"]:
        tr = {}
        fm.forward_seq(list(ids), tr, logits=False)
        for l in range(cfg.n_layers):
            for k in keys:
                x = tr[f"l{l}.{k}"]
                acc.setdefault((l, k), []).append(x.reshape(x.shape[0], -1))
        acc.setdefault((cfg.n_layers, "head_in"), []).append(tr["head_in"])
    out = {}
    print(f"{cfg.n_layers} layers, dim {cfg.dim}; {a.n} sequences, {sum(len(s) for s in d['held'])} tokens")
    print("per layer / tensor: max|x|; median over tokens of the token max; ratio; top channels by max|x| "
          "(channel:max); positions holding the max (position:count over sequences)")
    for (l, k), xs in sorted(acc.items()):
        X = np.concatenate(xs)
        tokmax = np.abs(X).max(1)
        chmax = np.abs(X).max(0)
        top = np.argsort(-chmax)[:4]
        pos = Counter()
        for x in xs:
            tm = np.abs(x).max(1)
            for p in np.where(tm > 0.25 * np.abs(X).max())[0]:
                pos[int(p)] += 1
        r = dict(max=float(np.abs(X).max()), med_tok_max=float(np.median(tokmax)), rms=float(np.sqrt((X ** 2).mean())),
                 top_ch=[(int(c), float(chmax[c])) for c in top], pos=pos.most_common(5))
        out[f"{l}.{k}"] = r
        if k in ("res_ffn", "attn_in", "attn_o", "ffn_in", "gate", "kr", "v", "head_in"):
            print(f"l{l:02d} {k:9s} max {r['max']:10.2f} medtokmax {r['med_tok_max']:8.3f} ratio "
                  f"{r['max'] / max(r['med_tok_max'], 1e-9):8.1f} rms {r['rms']:8.3f} top "
                  + " ".join(f"{c}:{v:.1f}" for c, v in r["top_ch"]) + "  pos " + str(r["pos"]))
    if a.json:
        open(a.json, "w").write(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
