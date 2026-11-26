"""Markdown attribution table from attrib.py results.

  python research/transformer/attr_table.py build/attr_smol/attrib.json [tag] [golden_key]
For each mechanism: 'only' = perplexity with only that mechanism integer (everything else ideal), shown as % over
float+ECSQ; 'loo' = perplexity with everything integer except that mechanism, shown as % of the golden excess removed.
"""
import json
import sys

from opentalas.transformer.batch import MECHS, KINDS


def main():
    r = json.load(open(sys.argv[1]))
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    pre = f"{tag}/" if tag else ""
    get = lambda k: r.get(pre + k, r.get(k) if not tag else None)
    fe = r.get(pre + "float_ecsq", r.get("float_ecsq"))["ppl"]
    g = get("golden")["ppl"]
    print(f"float+ECSQ {fe:.4f}, golden {g:.4f} ({g / fe:.4f}x)\n")
    print("| mechanism | only (ppl) | only: % over float+ECSQ | loo (ppl) | loo: % of excess removed |")
    print("|---|---:|---:|---:|---:|")
    keys = MECHS + [f"a8.{k}" for k in KINDS]
    for m in keys:
        o, l = get(f"only:{m}"), get(f"loo:{m}")
        if o is None and l is None:
            continue
        os_ = f"{o['ppl']:.4f} | {100 * (o['ppl'] / fe - 1):+.2f}" if o else "- | -"
        ls_ = f"{l['ppl']:.4f} | {100 * (g - l['ppl']) / (g - fe):+.0f}" if l else "- | -"
        print(f"| {m} | {os_} | {ls_} |")


if __name__ == "__main__":
    main()
