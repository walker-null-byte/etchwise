"""Markdown summary of the cloud 8B run: ppl table, bits to match, A8/KV8, zero-shot accuracies.

    python summarize.py research/quant/cloud8b
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "followup"))
import analyze as A  # noqa: E402

out = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent)
for f in sorted(out.glob("results_*.json")):
    rs = json.loads(f.read_text())
    model = rs[0]["model"]
    A.NAMES.setdefault(model, model)
    print(f"\n## {model}\n\n| method | block bpw | total bpw | WikiText-2 | C4 |\n|---|---:|---:|---:|---:|")
    for r in sorted(rs, key=lambda r: -r["block_bpw"]):
        print(f"| {r['label']} | {r['block_bpw']:.3f} | {r['total_bpw']:.3f} | {r['ppl']:.3f} | "
              f"{r.get('ppl_c4', float('nan')):.3f} |")
    print()
    print(A.md_bits(A.bits_table(rs, [model])))
    for r in rs:
        if "hw" in r:
            print(f"\nA8/KV8 for {r['label']}: W only {r['ppl']:.3f}; "
                  + "; ".join(f"{k} {v['ppl']:.3f}" for k, v in r["hw"].items()))
    t = out / f"tasks_{model}.json"
    if t.exists():
        tr = json.loads(t.read_text())
        tasks = list(tr[0]["tasks"])
        print("\n| method | " + " | ".join(tasks) + " | mean |\n|---|" + "---:|" * (len(tasks) + 1))
        for r in tr:
            v = [r["tasks"][k].get("acc_norm", r["tasks"][k]["acc"]) for k in tasks]
            print(f"| {r['label']} | " + " | ".join(f"{x * 100:.1f}" for x in v) + f" | {100 * sum(v) / len(v):.1f} |")
