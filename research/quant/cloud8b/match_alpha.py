"""Print the ECSQ alpha whose WikiText-2 ppl matches '3/6-bit mix g64 +Had +GPTQ' (log-ppl vs alpha interpolation).

    python match_alpha.py results.json model_key
"""
import json
import sys

import numpy as np

res = [r for r in json.load(open(sys.argv[1])) if r["model"] == sys.argv[2]]
target = next(r["ppl"] for r in res if r["label"] == "3/6-bit mix g64 +Had +GPTQ")
pts = sorted((r["cfg"]["alpha"], np.log(r["ppl"])) for r in res
             if r["family"] == "ECSQ +Had +GPTQ" and "| emb" not in r["label"])
a, lp = np.array(pts).T
t = np.log(target)
if t <= lp.min():
    print(f"{a[0]:.3f}")
elif t >= lp.max():
    print(f"{a[-1]:.3f}")
else:
    print(f"{float(np.interp(t, lp, a)):.3f}")  # ppl increases monotonically with alpha
