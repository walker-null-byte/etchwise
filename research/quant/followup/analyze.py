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
def hw_rows(names=("followup/res_hw.json", "followup/res_hw_kv.json", "followup/res_hw_kv2.json")):
    out = {}
    for name in names:
        for r in load(name):
            if "hw" not in r:
                continue
            d = out.setdefault((r["model"], r["label"]), {"model": r["model"], "label": r["label"],
                                                          "bpw": r["block_bpw"], "w_only": r["ppl"]})
            for k, v in r["hw"].items():
                d[k] = v["ppl"]
    return list(out.values())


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


def main():
    rs = all_seed0()
    summary = {}
    models = ["qwen2.5-0.5b", "smollm2-360m", "qwen2.5-1.5b"]
    print("## (1) bits to match: every fixed-rate format\n")
    lines = bits_table(rs, models)
    print(md_bits(lines))
    print("\n## (1b) fixed-rate Pareto frontier only\n")
    print(md_bits(lines, only_frontier=True))
    c4 = bits_table(rs, ["qwen2.5-0.5b", "qwen2.5-1.5b"], ppl="ppl_c4")
    print("\n## (1c) C4 validation\n")
    print(md_bits(c4, ppl_name="C4 ppl"))
    summary["bits_to_match"] = lines
    summary["bits_to_match_c4"] = c4

    print("\n## (2) seeds\n")
    summary["seeds"] = {}
    for model in ("qwen2.5-0.5b", "qwen2.5-1.5b"):
        seeds, rows, match = seed_table(model)
        if len(seeds) < 2:
            continue
        summary["seeds"][model] = {"seeds": seeds, "rows": rows, "match": match}
        print(f"{NAMES[model]}, seeds {seeds}\n\n| method | bpw | ppl mean +- std | per seed |\n|---|---:|---:|---|")
        for r in rows:
            print(f"| {r['label']} | {r['bpw_mean']:.3f} | {r['ppl_mean']:.3f} +- {r['ppl_std']:.3f} | "
                  + " / ".join(f"{v:.3f}" for v in r["ppl"]) + " |")
        for t, m in match.items():
            print(f"| ECSQ bpw to match {t} ({m['target_bpw']:.3f}) | | {m['mean']:.3f} +- {m['std']:.3f} | "
                  + " / ".join(f"{v:.3f}" for v in m["values"]) + " |")
        print()

    print("\n## (3) hardware arithmetic\n")
    hw = hw_rows()
    summary["hw"] = hw
    if hw:
        modes = []
        for d in hw:
            modes += [k for k in d if k not in ("model", "label", "bpw", "w_only") and k not in modes]
        print("| model | weights | bpw | W only | " + " | ".join(modes) + " |\n|---|---|---:|---:|"
              + "---:|" * len(modes))
        for d in hw:
            print(f"| {NAMES[d['model']]} | {d['label']} | {d['bpw']:.2f} | {d['w_only']:.3f} | "
                  + " | ".join(f"{d[m]:.3f}" if m in d else "" for m in modes) + " |")

    print("\n## (4) LM head / embedding ECSQ\n")
    em = emb_rows()
    summary["emb"] = em
    print("| model | config | block bpw | emb bpw | all-in bpw | WikiText-2 ppl | alphabet / max len |\n"
          "|---|---|---:|---:|---:|---:|---|")
    for d in em:
        print(f"| {NAMES[d['model']]} | {d['label']} | {d['block_bpw']:.3f} | {d['emb_bpw']:.3f} | "
              f"{d['total_bpw']:.3f} | {d['ppl']:.3f} | {d['emb_alphabet'] or ''} / {d['emb_maxlen'] or ''} |")

    print("\n## (5) zero-shot tasks (acc_norm; winogrande acc), % +- stderr\n")
    tr = task_rows()
    summary["tasks"] = [{k: v for k, v in d.items() if k != "tasks"} |
                        {"tasks": {t: x[:4] for t, x in d["tasks"].items()}} for d in tr]
    for model in models:
        rows = [d for d in tr if d["model"] == model]
        if not rows:
            continue
        tasks = list(rows[0]["tasks"])
        ns = ", ".join(f"{t} {rows[0]['tasks'][t][2]}/{rows[0]['tasks'][t][3]}" for t in tasks)
        print(f"{NAMES[model]} (docs: {ns})\n")
        print("| method | bpw | ppl | " + " | ".join(tasks) + " | mean | mean vs BF16 (paired) |\n|---|---:|---:|"
              + "---:|" * (len(tasks) + 2))
        ref = next((d for d in rows if d["label"] == "BF16"), None)
        for d in rows:
            vals = [d["tasks"][t][0] for t in tasks]
            pd_s = ""
            if ref is not None and d is not ref:
                # mean over tasks (equal weights) of the per-document paired difference, with its stderr
                ms, vs = [], []
                for t in tasks:
                    dt = np.asarray(d["tasks"][t][4], float) - np.asarray(ref["tasks"][t][4], float)
                    ms.append(dt.mean())
                    vs.append(dt.var(ddof=1) / len(dt))
                pd_s = f"{100 * np.mean(ms):+.1f} +- {100 * np.sqrt(np.sum(vs)) / len(tasks):.1f}"
            print(f"| {d['label']} | {d['bpw']:.2f} | {d['ppl']:.2f} | "
                  + " | ".join(f"{100 * d['tasks'][t][0]:.1f} +- {100 * d['tasks'][t][1]:.1f}" for t in tasks)
                  + f" | {100 * np.mean(vals):.1f} | {pd_s} |")
        print()
    (HERE / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
