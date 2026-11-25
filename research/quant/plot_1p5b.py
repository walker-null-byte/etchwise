"""Tables, "bits needed to match", Huffman/decoder stats, per-tensor bpw spread and plot for the Qwen2.5-1.5B scale check.

    .venv/bin/python research/quant/plot_1p5b.py     # writes ppl_vs_bits_1p5b.png, prints markdown
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot as P  # noqa: E402  (palette + markers of the original figure)

RES = json.loads((HERE / "results_1p5b.json").read_text())
SMALL = json.loads((HERE / "results.json").read_text())
FAM = "ECSQ +Had +GPTQ"
REFS = [("NVFP4 RTN", "NVFP4"), ("3/6-bit mix g64 +GPTQ", "3/6 mix"), ("INT3 g64 +Had +GPTQ", "INT3 g64 +Had +GPTQ")]
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def curve(rs, fam, key="block_bpw", ppl="ppl"):
    pts = sorted((r[key], r[ppl]) for r in rs if r["family"] == fam and key in r and ppl in r)
    return np.array(pts) if pts else np.zeros((0, 2))


def match(rs, fam, target, key="block_bpw", ppl="ppl"):
    """Smallest bpw with ppl <= target, log-ppl linear interpolation (as plot.bits_to_match)."""
    c = curve(rs, fam, key, ppl)
    for i in range(len(c)):
        if c[i, 1] <= target:
            if i == 0:
                return f"<= {c[0, 0]:.2f}"
            x0, y0, x1, y1 = c[i - 1, 0], np.log(c[i - 1, 1]), c[i, 0], np.log(c[i, 1])
            return f"{x0 + (np.log(target) - y0) / (y1 - y0) * (x1 - x0):.2f}"
    return "not reached"


def ref(rs, lab):
    return next((r for r in rs if r["label"] == lab), None)


def results_table():
    out = ["| method | block bpw | entropy bpw | total bpw | WikiText-2 ppl | C4 ppl |", "|---|---:|---:|---:|---:|---:|"]
    for r in sorted(RES, key=lambda r: -r["block_bpw"]):
        ent = f"{r['block_bpw_entropy']:.3f}" if "block_bpw_entropy" in r else ""
        out.append(f"| {r['label']} | {r['block_bpw']:.3f} | {ent} | {r['total_bpw']:.3f} | {r['ppl']:.3f} | "
                   f"{r.get('ppl_c4', float('nan')):.3f} |")
    return "\n".join(out)


def match_table():
    fams = [FAM] + sorted({r["family"] for r in RES if r["family"].startswith("ECSQ +Had +GPTQ seq")})
    out = ["| target (bpw) | eval | target ppl | " + " | ".join(f"{f} (Huffman)" for f in fams)
           + " | ECSQ entropy bound |", "|---|---|---:|" + "---:|" * (len(fams) + 1)]
    for lab, short in REFS:
        r = ref(RES, lab)
        if not r:
            continue
        for ppl, ev in (("ppl", "WikiText-2"), ("ppl_c4", "C4")):
            cells = [match(RES, f, r[ppl], ppl=ppl) for f in fams]
            out.append(f"| {short} ({r['block_bpw']:.2f}) | {ev} | {r[ppl]:.3f} | " + " | ".join(cells)
                       + f" | {match(RES, FAM, r[ppl], 'block_bpw_entropy', ppl)} |")
    return "\n".join(out)


def small_match_table():
    out = ["| target | eval | Qwen2.5-0.5B | SmolLM2-360M | Qwen2.5-1.5B (this run) |", "|---|---|---:|---:|---:|"]
    for lab, short in REFS[:2]:
        for ppl, ev in (("ppl", "WikiText-2"), ("ppl_c4", "C4")):
            cells = []
            for rs in ([r for r in SMALL if r["model"] == "qwen2.5-0.5b"],
                       [r for r in SMALL if r["model"] == "smollm2-360m"], RES):
                r = ref(rs, lab)
                cells.append(match(rs, FAM, r[ppl], ppl=ppl) if r and ppl in r else "n/a")
            out.append(f"| {short} | {ev} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def huffman_table():
    out = ["| alpha | block bpw | entropy bpw | pair-Huffman bpw | max alphabet | mean alphabet | max code len | "
           "code range | P(q=0) |", "|---:|---:|---:|---:|---:|---:|---:|---|---:|"]
    for r in sorted((r for r in RES if r["cfg"]["method"] == "ecsq"), key=lambda r: (r["family"], r["cfg"]["alpha"])):
        out.append(f"| {r['cfg']['alpha']} {'' if r['family'] == FAM else '(' + r['family'] + ')'} | "
                   f"{r['block_bpw']:.3f} | {r['block_bpw_entropy']:.3f} | {r['block_bpw_huff_pairs']:.3f} | "
                   f"{r['max_alphabet']} | {r['mean_alphabet']:.1f} | {r['max_code_len']} | "
                   f"[{r['q_range'][0]}, {r['q_range'][1]}] | {r['p_zero']:.3f} |")
    return "\n".join(out)


def spread(r):
    """Per-tensor bpw (Huffman payload + side info) min/median/max overall and per matrix type, plus per-row range."""
    ts = r["tensors"]
    bpw = np.array([t["bits"] / t["n"] for t in ts])
    w = np.array([t["n"] for t in ts], dtype=float)
    out = [f"alpha={r['cfg']['alpha']} (block bpw {r['block_bpw']:.3f}, WikiText {r['ppl']:.3f}, C4 {r['ppl_c4']:.3f})",
           "", "| tensors | count | min | median | max | max/min | weight-avg |", "|---|---:|---:|---:|---:|---:|---:|"]
    out.append(f"| all | {len(ts)} | {bpw.min():.3f} | {np.median(bpw):.3f} | {bpw.max():.3f} | "
               f"{bpw.max() / bpw.min():.2f} | {(bpw * w).sum() / w.sum():.3f} |")
    for ty in TYPES:
        m = np.array([t["name"] == ty for t in ts])
        b = bpw[m]
        out.append(f"| {ty} | {m.sum()} | {b.min():.3f} | {np.median(b):.3f} | {b.max():.3f} | "
                   f"{b.max() / b.min():.2f} | {(b * w[m]).sum() / w[m].sum():.3f} |")
    lo = min(t["row_bpw_q"][0] for t in ts)
    hi = max(t["row_bpw_q"][4] for t in ts)
    p1 = np.median([t["row_bpw_q"][1] for t in ts])
    p99 = np.median([t["row_bpw_q"][3] for t in ts])
    worst = max(t["row_bpw_q"][4] / max(t["bits"] / t["n"], 1e-9) for t in ts)
    out.append("")
    out.append(f"Per-row Huffman payload (no side info): min over all rows {lo:.3f}, max {hi:.3f} bits/weight; "
               f"median over tensors of the 1st / 99th row percentile {p1:.3f} / {p99:.3f}; "
               f"worst row / its tensor's mean bpw = {worst:.2f}.")
    # per-layer totals (lanes that own whole layers)
    L = max(t["layer"] for t in ts) + 1
    lb = np.array([sum(t["bits"] for t in ts if t["layer"] == li) / sum(t["n"] for t in ts if t["layer"] == li)
                   for li in range(L)])
    out.append(f"Per-layer bpw (all 7 matrices): min {lb.min():.3f} (layer {lb.argmin()}), median {np.median(lb):.3f}, "
               f"max {lb.max():.3f} (layer {lb.argmax()}).")
    return "\n".join(out)


def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.6))
    bf = ref(RES, "BF16")
    seqf = [f for f in sorted({r["family"] for r in RES}) if "seqGPTQ" in f]
    lines = [(FAM, "#2a78d6", "o")] + [(f, "#1baf7a", "^") for f in seqf]
    pts = {"NVFP4 RTN": "P", "MXFP4 RTN": "X", "3/6-bit mix g64 +GPTQ": "h", "INT3 g64 +Had +GPTQ": "<",
           "INT4 per-row +Had +GPTQ": ">"}
    for ax, ppl, name in ((axes[0], "ppl", "WikiText-2 test"), (axes[1], "ppl_c4", "C4 validation (128 x 2048)")):
        for fam, col, mk in lines:
            c = curve(RES, fam, ppl=ppl)
            if len(c):
                ax.plot(c[:, 0], c[:, 1], color=col, lw=2, marker=mk, ms=7, label=fam, markeredgecolor="white",
                        markeredgewidth=1)
        for r in RES:
            if r["label"] in pts:
                ax.plot(r["block_bpw"], r[ppl], marker=pts[r["label"]], color="#52514e", ms=9, ls="none",
                        label=r["label"])
                ax.annotate(r["label"], (r["block_bpw"], r[ppl]), textcoords="offset points",
                            xytext=(-70, 9) if r["label"].startswith("3/6") else (6, 4), fontsize=7.5, color="#52514e")
            if r["family"] == "ECSQ +Had RTN":
                ax.plot(r["block_bpw"], r[ppl], marker="s", color="#eb6834", ms=8, ls="none",
                        label="ECSQ +Had RTN")
                ax.annotate(f"ECSQ RTN a={r['cfg']['alpha']}: {r[ppl]:.1f}", (r["block_bpw"], min(r[ppl], 1e9)),
                            textcoords="offset points", xytext=(6, 4), fontsize=7.5, color="#52514e")
        if bf:
            ax.axhline(bf[ppl], color="#0b0b0b", lw=1, ls="--", label=f"BF16")
        ax.set_yscale("log")
        base = bf[ppl] if bf else 9
        ys = [r[ppl] for r in RES if r["family"] != "ECSQ +Had RTN"]
        top = min(max(ys) * 1.05, base * 2.5)
        ax.set_ylim(base * 0.97, top)
        tk = [t for t in (9, 9.5, 10, 10.5, 11, 12, 13, 14, 15, 16, 18, 20, 22, 25, 30) if base * 0.97 <= t <= top]
        ax.set_yticks(tk)
        ax.set_yticklabels([str(t) for t in tk])
        ax.minorticks_off()
        ax.set_xlim(2.0, 4.7)
        ax.set_xlabel("bits per weight, transformer-block linears (incl. scales + code tables)")
        ax.set_ylabel(f"{name} perplexity (seqlen 2048, log scale)")
        ax.set_title(name)
        ax.grid(True, color="#e6e5e0", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.suptitle("Qwen2.5-1.5B: perplexity vs bits/weight (GPTQ calibrated on 64 C4-train + 64 WikiText-2-train "
                 "x 2048 tokens)", fontsize=11)
    h, l = axes[0].get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    fig.legend(list(seen.values()), list(seen), loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")


def main():
    plot(HERE / "ppl_vs_bits_1p5b.png")
    print("### Results\n")
    print(results_table())
    print("\n### Bits to match\n")
    print(match_table())
    print("\n### Compared with the small models (ECSQ +Had +GPTQ, Huffman bpw)\n")
    print(small_match_table())
    print("\n### Huffman / decoder stats\n")
    print(huffman_table())
    mix = ref(RES, "3/6-bit mix g64 +GPTQ")
    if mix:
        print(f"\n3/6 mix: {mix['mix_frac_6bit'] * 100:.1f} % of block weights at 6 bit, "
              f"{len(mix['mix_selected'])} matrices: "
              + ", ".join(f"{t}: {sum(s.endswith(t) for s in mix['mix_selected'])}" for t in TYPES))
    print("\n### Per-tensor bpw spread\n")
    for r in sorted((r for r in RES if r["family"] == FAM), key=lambda r: r["cfg"]["alpha"]):
        print(spread(r) + "\n")


if __name__ == "__main__":
    sys.exit(main())
