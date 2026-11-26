"""Tables and plots for the review follow-up experiments (REPORT.md section "Review follow-up experiments").

    .venv/bin/python research/quant/followup/analyze.py      # prints markdown, writes followup/*.png + summary.json

Inputs (all in research/quant): results.json / results_1p5b.json (original study, seed 0) and followup/res_*.json.
"Bits to match": smallest ECSQ +Had +GPTQ block bpw whose perplexity equals the target, by linear interpolation of
log-ppl between measured ECSQ points of the same model / seed / eval set (as plot.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
Q = HERE.parent
NAMES = {"qwen2.5-0.5b": "Qwen2.5-0.5B", "smollm2-360m": "SmolLM2-360M", "qwen2.5-1.5b": "Qwen2.5-1.5B"}
ECSQ = "ECSQ +Had +GPTQ"


def load(name):
    p = (Q / name) if not name.startswith("followup/") else (HERE / name.split("/", 1)[1])
    return json.loads(p.read_text()) if p.exists() else []


def seed0(rs):
    return [r for r in rs if not r.get("seed")]


def all_seed0():
    rs = load("results.json") + load("results_1p5b.json") + load("followup/res_baselines.json")
    rs = [r for r in rs if "| emb" not in r["label"]]
    out = {}
    for r in seed0(rs):  # later files win on duplicate labels
        out[(r["model"], r["label"])] = r
    return list(out.values())


def is_fixed(r):
    lab = r["label"]
    return not (lab.startswith("ECSQ") or lab.startswith("BF16") or "seqGPTQ" in lab)


def ecsq_curve(rs, model, ppl="ppl", seed=0, key="block_bpw"):
    pts = sorted((r[key], r[ppl]) for r in rs if r["model"] == model and r["family"] == ECSQ
                 and r.get("seed", 0) == seed and ppl in r and "seqGPTQ" not in r["label"])
    return np.array(pts) if pts else np.zeros((0, 2))


def interp_bits(c, target):
    """log-ppl interpolation; linear extrapolation from the two nearest points outside the range (flagged)."""
    c = c[np.argsort(c[:, 0])]
    lp = np.log(c[:, 1])
    t = np.log(target)
    for i in range(len(c) - 1):
        lo, hi = sorted((lp[i], lp[i + 1]))
        if lo <= t <= hi:
            return float(c[i, 0] + (t - lp[i]) / (lp[i + 1] - lp[i]) * (c[i + 1, 0] - c[i, 0])), ""
    if t < lp.min():  # better than the best ECSQ point
        i, j = len(c) - 2, len(c) - 1
    else:
        i, j = 0, 1
    return float(c[i, 0] + (t - lp[i]) / (lp[j] - lp[i]) * (c[j, 0] - c[i, 0])), "extrap."


def frontier(rs, model, ppl="ppl"):
    """Fixed-rate Pareto frontier: formats not beaten by another fixed-rate format at <= bpw and <= ppl."""
    fx = [r for r in rs if r["model"] == model and is_fixed(r) and ppl in r]
    return sorted([r for r in fx if not any(o is not r and o["block_bpw"] <= r["block_bpw"] and o[ppl] < r[ppl]
                                            for o in fx)], key=lambda r: r["block_bpw"])


def bits_table(rs, models, ppl="ppl"):
    lines = []
    for model in models:
        c = ecsq_curve(rs, model, ppl)
        if len(c) < 2:
            continue
        fr = {id(r) for r in frontier(rs, model, ppl)}
        fx = sorted([r for r in rs if r["model"] == model and is_fixed(r) and ppl in r], key=lambda r: -r["block_bpw"])
        for r in fx:
            b, flag = interp_bits(c, r[ppl])
            lines.append({"model": model, "label": r["label"], "bpw": r["block_bpw"], "ppl": r[ppl],
                          "ecsq_bpw": b, "flag": flag, "saving": r["block_bpw"] - b,
                          "saving_pct": 100 * (r["block_bpw"] - b) / r["block_bpw"], "frontier": id(r) in fr})
    return lines


def md_bits(lines, only_frontier=False, ppl_name="WikiText-2 ppl"):
    out = [f"| model | fixed-rate format | bpw | {ppl_name} | ECSQ bpw to match | saving | frontier |",
           "|---|---|---:|---:|---:|---:|:---:|"]
    for l in lines:
        if only_frontier and not l["frontier"]:
            continue
        out.append(f"| {NAMES[l['model']]} | {l['label']} | {l['bpw']:.3f} | {l['ppl']:.3f} | "
                   f"{l['ecsq_bpw']:.2f}{' (' + l['flag'] + ')' if l['flag'] else ''} | "
                   f"{l['saving']:+.2f} ({l['saving_pct']:.0f} %) | {'yes' if l['frontier'] else ''} |")
    return "\n".join(out)


# ------------------------------------------------------------------ seeds (M4)
SEED_METHODS = ["ECSQ a=0.470 +Had +GPTQ", "ECSQ a=0.550 +Had +GPTQ", "ECSQ a=0.670 +Had +GPTQ",
                "INT3 g64 +Had +GPTQ", "3/6-bit mix g64 +Had +GPTQ"]


def seed_records(model):
    """{seed: {base label: record}} from seed 0 (original + baselines files) and followup/res_seeds.json."""
    out = {}
    for r in all_seed0():
        if r["model"] == model:
            out.setdefault(0, {})[r["label"]] = r
    for r in load("followup/res_seeds.json"):
        if r["model"] == model:
            base = r["label"].rsplit(" s", 1)[0] if r.get("seed") else r["label"]
            out.setdefault(r.get("seed", 0), {})[base] = r
    return out


def seed_table(model, ppl="ppl"):
    sr = seed_records(model)
    seeds = sorted(k for k, v in sr.items() if all(m in v for m in SEED_METHODS if not m.startswith("ECSQ a=0.47"))
                   and "ECSQ a=0.550 +Had +GPTQ" in v)
    rows = []
    for m in SEED_METHODS:
        v = [sr[s][m][ppl] for s in seeds if m in sr[s] and ppl in sr[s][m]]
        b = [sr[s][m]["block_bpw"] for s in seeds if m in sr[s] and ppl in sr[s][m]]
        if v:
            rows.append({"label": m, "n": len(v), "ppl_mean": float(np.mean(v)),
                         "ppl_std": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"),
                         "bpw_mean": float(np.mean(b)), "ppl": v})
    match = {}
    for tgt in ("INT3 g64 +Had +GPTQ", "3/6-bit mix g64 +Had +GPTQ"):
        bb = []
        for s in seeds:
            c = np.array(sorted((r["block_bpw"], r[ppl]) for k, r in sr[s].items()
                                if r["family"] == ECSQ and ppl in r and "| emb" not in k))
            if tgt in sr[s] and len(c) >= 2:
                bb.append(interp_bits(c, sr[s][tgt][ppl])[0])
        if bb:
            match[tgt] = {"n": len(bb), "mean": float(np.mean(bb)),
                          "std": float(np.std(bb, ddof=1)) if len(bb) > 1 else float("nan"), "values": bb,
                          "target_bpw": sr[seeds[0]][tgt]["block_bpw"]}
    return seeds, rows, match


# ------------------------------------------------------------------ hardware arithmetic (M2)
def hw_rows(name="followup/res_hw.json"):
    out = []
    for r in load(name):
        if "hw" not in r:
            continue
        d = {"model": r["model"], "label": r["label"], "bpw": r["block_bpw"], "w_only": r["ppl"]}
        for k, v in r["hw"].items():
            d[k] = v["ppl"]
        out.append(d)
    return out


# ------------------------------------------------------------------ LM head (C2)
def emb_rows(name="followup/res_emb.json"):
    out = []
    for r in load(name):
        n_emb = r["n_total"] - r["n_block"]  # embedding + norms/biases (small)
        out.append({"model": r["model"], "label": r["label"], "block_bpw": r["block_bpw"],
                    "emb_bpw": r.get("emb_bpw"), "total_bpw": r["total_bpw"], "ppl": r["ppl"],
                    "ppl_c4": r.get("ppl_c4"), "emb_alphabet": r.get("emb_stats", {}).get("alphabet"),
                    "emb_maxlen": r.get("emb_stats", {}).get("max_code_len")})
    return out


# ------------------------------------------------------------------ downstream (M4)
def task_rows(name="followup/res_tasks.json"):
    out = []
    for r in load(name):
        if "tasks" not in r:
            continue
        d = {"model": r["model"], "label": r["label"], "bpw": r["block_bpw"], "ppl": r["ppl"], "tasks": {}}
        for t, v in r["tasks"].items():
            key = "acc" if t == "winogrande" else "acc_norm"
            d["tasks"][t] = (v[key], v[key + "_stderr"], v["n"], v["n_total"], v.get("correct_norm", v["correct"]))
        out.append(d)
    return out


def paired_diff(a, b):
    """mean and stderr of the per-document difference of two 0/1 vectors (same documents)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


if __name__ == "__main__":
    rs = all_seed0()
    lines = bits_table(rs, ["qwen2.5-0.5b", "smollm2-360m", "qwen2.5-1.5b"])
    print(md_bits(lines))
    sys.exit(0)
