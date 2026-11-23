"""Synthesize the stream-ROM lane variants with Yosys and write research/hw/lane_synth.json.

    .venv/bin/python research/hw/run_lanes.py [--jobs 8]

Every number here is MEASURED (Yosys generic-gate synthesis + ABC, transistors from the cell table in
opentalas/synth.py, extended for enable/reset flip-flops in opentalas/arch/lanes.py). No timing/P&R.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from opentalas.arch import lanes as L

OUT = Path(__file__).resolve().parent / "lane_synth.json"


def designs():
    probs = L.laplace_probs(31, 1.5)           # entropy ~2.98 b, Huffman mean ~3.06 b
    ds = []
    for W in (1, 4, 16):
        ds.append(("nvfp4", L.gen_nvfp4_lane(W)))
    ds.append(("nvfp4_no_share3x", L.gen_nvfp4_lane(16, share3x=False)))
    ds.append(("x3_pre", L.gen_x3_pre(16)))
    for lmax, F in ((8, 8), (12, 16), (16, 16)):
        ds.append((f"huffdec_l{lmax}", L.gen_huffdec(L.build_code(probs, lmax), F)))
    code = L.build_code(probs, 12)
    for W in (1, 4, 16):
        ds.append(("ecsq", L.gen_ecsq_lane(W, code, 16)))
    for W in (1, 4, 16):
        ds.append(("sq6", L.gen_sq_lane(W, 6)))
    ds.append(("sq4", L.gen_sq_lane(16, 4)))
    for W in (1, 4, 16):
        ds.append(("mac_int8", L.gen_sq_lane(W, 8, acc_w=32)))
    for b in (4, 6, 8):
        cb = L.make_codebook(b)
        ds.append((f"vq_pre_b{b}", L.gen_vq_pre(b, 1, cb)))
        for P in (1, 2, 8):
            ds.append((f"vq_b{b}", L.gen_vq_lane(b, P)))
    return ds, dict(entropy=L.entropy(probs), mean_len=code.mean_length(probs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    ds, meta = designs()
    t = time.time()
    res = L.synth_many([d for _, d in ds], jobs=a.jobs)
    booth = L.synth_many([d for n, d in ds if n in ("sq6", "mac_int8", "ecsq")], jobs=a.jobs, booth=True)
    out = []
    for (name, d), r in zip(ds, res):
        r["name"] = name
        out.append(r)
    for (name, d), r in zip([x for x in ds if x[0] in ("sq6", "mac_int8", "ecsq")], booth):
        r["name"] = name + "_booth"
        out.append(r)
    OUT.write_text(json.dumps(dict(meta=meta, seconds=time.time() - t, results=out), indent=1))
    for r in out:
        i = r["info"]
        key = ",".join(f"{k}={v}" for k, v in i.items() if k in ("W", "b", "P", "lmax", "F", "qbits"))
        print(f"{r['name']:18s} {key:22s} tr={r['transistors']:>9,}  ff_tr={r['ff_transistors']:>7,}  "
              f"tr/(w/clk)={r['tr_per_wpc'] or 0:>9.0f}")
    print(f"{time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
