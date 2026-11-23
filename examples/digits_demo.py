"""End-to-end OpenTalas demo on sklearn digits (8x8 images -> MLP 64-32-10)."""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from opentalas.cli import compile_model
from opentalas.formats import quantize
from opentalas.frontend import from_sklearn
from opentalas.golden import forward
from opentalas.nodes import NODES
from opentalas.sim import run_sim
from opentalas.synth import synthesize, format_report


def main(out="build/digits") -> int:
    out = Path(out)
    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
    clf = MLPClassifier(hidden_layer_sizes=(32,), activation="relu", max_iter=600, random_state=0).fit(Xtr, ytr)
    model = from_sklearn(clf, "digits_mlp")
    acc = lambda logits: float((np.argmax(logits, 1) == yte).mean())
    rows = {"float32/64 (sklearn)": acc(clf.predict_proba(Xte))}
    deq = {f: [quantize(L.W, f).dequantize() for L in model.layers] for f in ("int4", "mxfp4", "nvfp4")}
    for f in ("int4", "mxfp4", "nvfp4"):
        rows[f"{f.upper()} dequantized float"] = acc(model.forward(Xte, deq[f]))
    report = ["# OpenTalas digits demo", "",
              f"Model: sklearn MLPClassifier 64-32-10 ReLU; train {len(Xtr)} / test {len(Xte)} images.", ""]
    results = {}
    from concurrent.futures import ThreadPoolExecutor
    from opentalas.golden import quantize_input
    xqs, hws = {}, {}
    for f in ("mxfp4", "nvfp4"):
        hws[f] = compile_model(model, f, out / f, calib=Xtr, n_vectors=0)
        xqs[f] = quantize_input(Xte, hws[f].in_scale)
        rows[f"{f.upper()} hardware-integer golden"] = acc(forward(hws[f], xq=xqs[f]))

    def sim_and_synth(f):  # both formats run in parallel (CXXRTL g++ build dominates runtime)
        t = time.time()
        sim = run_sim(out / f, vectors=xqs[f])
        return dict(sim=sim, syn=synthesize(out / f), secs=time.time() - t)

    with ThreadPoolExecutor(2) as ex:
        for f, r in zip(("mxfp4", "nvfp4"), ex.map(sim_and_synth, ("mxfp4", "nvfp4"))):
            results[f] = r
            print(f"[{f}] RTL sim: {r['sim']['match']}/{r['sim']['n']} vectors bit-exact with golden ({r['secs']:.0f}s)")
            print(format_report(r["syn"], f))
    print("\nTest accuracy (%d test images):" % len(yte))
    for k, v in rows.items():
        print(f"  {k:<34s} {v * 100:6.2f}%")
    report += ["## Accuracy", "", "| model | test accuracy |", "|---|---|"]
    report += [f"| {k} | {v * 100:.2f}% |" for k, v in rows.items()]
    report += ["", "## RTL simulation (CXXRTL) vs golden", ""]
    for f, r in results.items():
        report.append(f"- {f}: {r['sim']['match']}/{r['sim']['n']} bit-exact")
    report += ["", "## Synthesis (Yosys, generic gates -> transistor estimate)", "",
               "| format | gates | transistors | params | nonzero | tr/param | tr/nonzero |", "|---|---|---|---|---|---|---|"]
    for f, r in results.items():
        s = r["syn"]
        report.append(f"| {f} | {s['gates']:,} | {s['transistors']:,} | {s['params']} | {s['nonzero']} | "
                      f"{s['tr_per_param']:.1f} | {s['tr_per_nonzero']:.1f} |")
    report += ["", "## Projected area (mm^2) per node", "", "| node | " + " | ".join(results) + " |",
               "|---|" + "---|" * len(results)]
    for n in NODES:
        report.append(f"| {n} | " + " | ".join(f"{results[f]['syn']['area_mm2'][n]:.5f}" for f in results) + " |")
    (out / "report.md").write_text("\n".join(report) + "\n")
    print(f"\nreport written to {out / 'report.md'}")
    ok = all(r["sim"]["bit_exact"] for r in results.values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "build/digits"))
