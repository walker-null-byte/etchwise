"""Cost of limiting the Huffman code length (decoder sizing), on Hadamard-rotated Qwen2.5-0.5B weights.

RTN codes on the ECSQ grid (alpha * row std) for 12 sample tensors (layers 2/12/22; q, k, up, down).
Prints the weight-averaged gap (Huffman average length - Shannon entropy) in bits/weight per max length.
    .venv/bin/python research/quant/huffman_maxlen.py
"""
import glob
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from opentalas.ecsq import RandomizedHadamard, ecsq_rtn, entropy_bits, huffman_code_lengths, row_steps  # noqa: E402

f = safe_open(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/snapshots/*/"
                                         "model.safetensors"))[0], "pt")
MAXLENS = (6, 7, 8, 10, 12, 16)
gap, alph = {}, {}
for li in (2, 12, 22):
    for n in ["self_attn.q_proj", "self_attn.k_proj", "mlp.up_proj", "mlp.down_proj"]:
        W = f.get_tensor(f"model.layers.{li}.{n}.weight").float().numpy().astype(np.float64)
        Wr = RandomizedHadamard(W.shape[1], seed=li).apply(W)
        for a in (1.2, 0.97, 0.55, 0.39):
            st, _ = row_steps(Wr, a)
            c = ecsq_rtn(Wr, st)
            cnt = np.bincount((c - c.min()).ravel())
            H = entropy_bits(cnt)
            alph[a] = max(alph.get(a, 0), int((cnt > 0).sum()))
            for L in MAXLENS:
                l = huffman_code_lengths(cnt, L)
                gap.setdefault((a, L), []).append(((cnt * l).sum() / cnt.sum() - H, cnt.sum()))
print("| alpha | max alphabet | " + " | ".join(f"L<={L}" for L in MAXLENS) + " |")
print("|---|---:|" + "---:|" * len(MAXLENS))
for a in (1.2, 0.97, 0.55, 0.39):
    cells = []
    for L in MAXLENS:
        v = np.array(gap[(a, L)])
        cells.append(f"{(v[:, 0] * v[:, 1]).sum() / v[:, 1].sum():.3f}")
    print(f"| {a} | {alph[a]} | " + " | ".join(cells) + " |")
