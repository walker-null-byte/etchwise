"""ECSQ vs the fair fixed-rate baselines (rotated GPTQ formats), one panel per model -> followup/fair_baselines.png.

    .venv/bin/python research/quant/followup/plot_followup.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"
ECSQ_COL = "#2a78d6"
FRONT_COL = "#e34948"
# fixed-rate formats drawn (label -> short tag); unrotated / RTN references in grey
SHOW = {"NVFP4 RTN": "NVFP4 RTN", "MXFP4 RTN": "MXFP4 RTN", "3/6-bit mix g64 +GPTQ": "3/6 (no Had)",
        "INT3 g64 +GPTQ": "INT3 g64 (no Had)"}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rs = A.all_seed0()
    models = [m for m in A.NAMES if len(A.ecsq_curve(rs, m)) >= 2]
    fig, axes = plt.subplots(1, len(models), figsize=(6.2 * len(models), 5.6), squeeze=False)
    for ax, model in zip(axes[0], models):
        c = A.ecsq_curve(rs, model)
        c = c[(c[:, 0] >= 2.2) & (c[:, 0] <= 4.0)]
        ax.plot(c[:, 0], c[:, 1], color=ECSQ_COL, lw=2, marker="o", ms=7, markeredgecolor="white",
                markeredgewidth=1, label="ECSQ +Had +GPTQ (variable rate)")
        fr = [r for r in A.frontier(rs, model) if r["block_bpw"] >= 2.4]
        fx = np.array([(r["block_bpw"], r["ppl"]) for r in fr])
        ax.step(fx[:, 0], fx[:, 1], where="post", color=FRONT_COL, lw=1.2, alpha=0.5)
        ax.plot(fx[:, 0], fx[:, 1], ls="none", marker="s", ms=8, color=FRONT_COL, markeredgecolor="white",
                markeredgewidth=1, label="best fixed-rate formats (Pareto frontier)")
        for k, r in enumerate(fr):
            ax.annotate(r["label"].replace(" +Had", "+H").replace(" +GPTQ", "+G"), (r["block_bpw"], r["ppl"]),
                        textcoords="offset points", xytext=(4, 6) if k % 2 else (4, -12), fontsize=7, color=INK,
                        ha="left")
        for r in rs:
            if r["model"] == model and r["label"] in SHOW and r not in fr:
                ax.plot(r["block_bpw"], r["ppl"], marker="D", ms=6, ls="none", color=MUTED)
                ax.annotate(SHOW[r["label"]], (r["block_bpw"], r["ppl"]), textcoords="offset points",
                            xytext=(6, -10), fontsize=7, color=MUTED)
        bf = [r for r in rs if r["model"] == model and r["label"] == "BF16"]
        if bf:
            ax.axhline(bf[0]["ppl"], color=INK, lw=1, ls="--")
            ax.annotate(f"BF16 {bf[0]['ppl']:.2f}", (2.25, bf[0]["ppl"]), textcoords="offset points",
                        xytext=(0, 3), fontsize=7, color=INK)
        ax.set_yscale("log")
        base = bf[0]["ppl"] if bf else c[:, 1].min()
        ax.set_ylim(base * 0.97, base * 1.6)
        ticks = [t for t in np.arange(8, 22, 0.5 if base < 10 else 1.0) if base * 0.97 <= t <= base * 1.6]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlim(2.2, 4.8)
        ax.set_xlabel("bits per weight, block linears (incl. scales + code tables)")
        ax.set_ylabel("WikiText-2 perplexity (log scale)")
        ax.set_title(A.NAMES[model], color=INK)
        ax.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = axes[0][0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h.append(Line2D([], [], marker="D", ls="none", color=MUTED))
    l.append("weaker references (RTN / unrotated)")
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(HERE / "fair_baselines.png", dpi=150, facecolor=SURF)


if __name__ == "__main__":
    main()
