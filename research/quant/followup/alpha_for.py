"""Print the ECSQ alpha whose WikiText-2 ppl matches a target method (log-ppl vs alpha interpolation, seed 0).

    python alpha_for.py MODEL "TARGET LABEL" results.json [more.json ...]   (paths relative to research/quant)
"""
import json
import sys
from pathlib import Path

import numpy as np

Q = Path(__file__).resolve().parents[1]
model, target = sys.argv[1], sys.argv[2]
rs = [r for f in sys.argv[3:] if (Q / f).exists() for r in json.loads((Q / f).read_text())
      if r["model"] == model and not r.get("seed")]
t = np.log(next(r["ppl"] for r in rs if r["label"] == target))
pts = sorted({r["cfg"]["alpha"]: np.log(r["ppl"]) for r in rs
              if r["family"] == "ECSQ +Had +GPTQ" and "seqGPTQ" not in r["label"]}.items())
a, lp = np.array(pts).T
print(f"{float(np.interp(t, lp, a)):.3f}")
