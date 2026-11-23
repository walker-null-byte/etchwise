"""Plot perplexity vs block-linear bits/weight from results.json and print a markdown results table.

    python research/quant/plot.py            # writes ppl_vs_bits.png, prints tables + "bits to match"
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = json.loads((HERE / "results.json").read_text())
MODEL_NAMES = {"qwen2.5-0.5b": "Qwen2.5-0.5B", "smollm2-360m": "SmolLM2-360M"}

# swept families drawn as lines (fixed categorical order, reference palette slots 1..6)
# (the clipped no-Hadamard ECSQ ablations "ECSQ +GPTQ" / "ECSQ RTN" are left out of the figure: mostly off scale,
#  see the table)
LINES = [("ECSQ +Had +GPTQ", "#2a78d6", "o"), ("ECSQ +Had RTN", "#eb6834", "s"),
         ("ECSQ +GPTQ qmax=1023", "#1baf7a", "^"), ("VQ2 +Had +GPTQ", "#6250d6", "D"),
         ("INT per-row +Had +GPTQ", "#008300", "p"), ("INT g64 +Had +GPTQ", "#e34948", "h")]
# single fixed-rate reference points: ink markers with direct labels
POINTS = {"NVFP4 RTN": "P", "MXFP4 RTN": "X", "INT4 g128 RTN": "*", "INT3 g64 RTN": "<",
          "INT3 g64 +GPTQ": ">", "3/6-bit mix g64 +GPTQ": "h", "3/6-bit mix g64 RTN": "H",
          "INT3 per-row +GPTQ": "1", "INT4 per-row +GPTQ": "2", "VQ2 b=5 +Had RTN": "d"}


OFFSETS = {"INT4 per-row +GPTQ": (-30, -14), "INT4 g128 RTN": (6, 4), "INT3 g64 +GPTQ": (-20, 8),
           "INT3 per-row +GPTQ": (6, -10), ("smollm2-360m", "3/6-bit mix g64 +GPTQ"): (-40, -16),
           ("smollm2-360m", "INT4 per-row +GPTQ"): (-118, 2)}
YMAX = 40.0


def by_model(model):
    return [r for r in RES if r["model"] == model]


def curve(rs, fam, key="block_bpw"):
    pts = sorted((r[key], r["ppl"]) for r in rs if r["family"] == fam and key in r)
    return np.array(pts) if pts else np.zeros((0, 2))


def bits_to_match(rs, fam, target_ppl, key="block_bpw"):
    """Smallest bpw on the family's curve with ppl <= target (log-ppl linear interpolation between points)."""
    c = curve(rs, fam, key)
    if len(c) == 0:
        return None
    c = c[np.argsort(c[:, 0])]
    for i in range(len(c)):
        if c[i, 1] <= target_ppl:
            if i == 0:
                return (float(c[0, 0]), "at or below the lowest sampled rate")
            x0, y0, x1, y1 = c[i - 1, 0], np.log(c[i - 1, 1]), c[i, 0], np.log(c[i, 1])
            t = (np.log(target_ppl) - y0) / (y1 - y0)
            return (float(x0 + t * (x1 - x0)), "interpolated")
    return (None, "not reached in the sampled range")


def table(model):
    rs = sorted(by_model(model), key=lambda r: (-r["block_bpw"]))
    lines = ["| method | block bpw (Huffman) | block bpw (entropy) | total bpw | WikiText-2 ppl |",
             "|---|---:|---:|---:|---:|"]
    for r in rs:
        ent = f"{r['block_bpw_entropy']:.3f}" if "block_bpw_entropy" in r else ""
        lines.append(f"| {r['label']} | {r['block_bpw']:.3f} | {ent} | {r['total_bpw']:.3f} | {r['ppl']:.3f} |")
    return "\n".join(lines)


def plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    models = [m for m in MODEL_NAMES if by_model(m)]
    fig, axes = plt.subplots(1, len(models), figsize=(7.2 * len(models), 7.0), squeeze=False)
    for ax, model in zip(axes[0], models):
        rs = by_model(model)
        bf = [r for r in rs if r["label"] == "BF16"]
        ymax = 1.0
        for fam, col, mk in LINES:
            c = curve(rs, fam)
            if len(c):
                ax.plot(c[:, 0], c[:, 1], color=col, lw=2, marker=mk, ms=7, label=fam,
                        markeredgecolor="white", markeredgewidth=1)
                ymax = max(ymax, c[:, 1].max())
        for r in rs:
            fam = r["label"]
            if fam in POINTS:
                ax.plot(r["block_bpw"], r["ppl"], marker=POINTS[fam], color="#52514e", ms=9, ls="none",
                        label=fam)
                ax.annotate(fam, (r["block_bpw"], r["ppl"]), textcoords="offset points",
                            xytext=OFFSETS.get((model, fam), OFFSETS.get(fam, (6, 4))), fontsize=7.5, color="#52514e")
        if bf:
            ax.axhline(bf[0]["ppl"], color="#0b0b0b", lw=1, ls="--", label=f"BF16 ({bf[0]['ppl']:.2f})")
        ax.set_yscale("log")
        base = bf[0]["ppl"] if bf else 10
        ax.set_ylim(base * 0.97, YMAX)
        ticks = [t for t in (10, 11, 12, 13, 14, 15, 16, 18, 20, 25, 30, 40) if base * 0.97 <= t <= YMAX]
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(t) for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(1.8, 4.8)
        shown = {f for f, _, _ in LINES} | set(POINTS) | {"BF16"}
        off = [r for r in rs if r["ppl"] > YMAX and (r["family"] in shown or r["label"] in shown)]
        if off:
            txt = "Off scale (ppl > %g): " % YMAX + "; ".join(
                f"{r['label']} {r['block_bpw']:.2f} bpw -> {r['ppl']:.0f}" for r in sorted(off, key=lambda r: r['block_bpw']))
            import textwrap
            ax.text(0.0, -0.13, "\n".join(textwrap.wrap(txt, 120)), transform=ax.transAxes, ha="left", va="top",
                    fontsize=6.5, color="#52514e")
        ax.set_xlabel("bits per weight, transformer-block linears (incl. scales + code tables)")
        ax.set_ylabel("WikiText-2 test perplexity (seqlen 2048, log scale)")
        ax.set_title(MODEL_NAMES[model])
        ax.grid(True, which="both", color="#e6e5e0", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    handles, labels = {}, []
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            key = "BF16" if l.startswith("BF16") else l
            if key not in handles:
                handles[key] = h
                labels.append(l if key != "BF16" else "BF16 (dashed)")
    fig.legend(list(handles.values()), labels, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=150, facecolor="#fcfcfb")


def main():
    plot(HERE / "ppl_vs_bits.png")
    for model in MODEL_NAMES:
        rs = by_model(model)
        if not rs:
            continue
        print(f"\n### {MODEL_NAMES[model]}\n")
        print(table(model))
        refs = {r["label"]: r["ppl"] for r in rs}
        for ref in ("NVFP4 RTN", "3/6-bit mix g64 +GPTQ", "INT3 g64 +GPTQ"):
            if ref not in refs:
                continue
            print(f"\nbits to match {ref} (ppl {refs[ref]:.3f}):")
            for fam, _, _ in LINES:
                m = bits_to_match(rs, fam, refs[ref])
                if m:
                    print(f"  {fam}: {m}")
            for key in ("block_bpw_entropy", "block_bpw_huff_pairs"):
                print(f"  ECSQ +Had +GPTQ [{key}]: {bits_to_match(rs, 'ECSQ +Had +GPTQ', refs[ref], key)}")


if __name__ == "__main__":
    sys.exit(main())
