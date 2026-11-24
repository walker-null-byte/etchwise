"""stories260K on OpenTalas: compile to an ECSQ hardwired-weight chip design, check the integer golden model against
float, simulate the generated RTL bit-exactly, synthesise the logic.

    python examples/stories260k_demo.py [--out build/stories260k] [--quick]

Needs models/stories260K.pt, models/tok512.model and models/TinyStoriesV2-GPT4-valid.txt (see README).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "stories260K.pt"))
    ap.add_argument("--out", default=str(ROOT / "build" / "stories260k"))
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.55)
    ap.add_argument("--quick", action="store_true", help="skip synthesis, fewer held-out stories and RTL steps")
    a = ap.parse_args(argv)
    if not Path(a.model).exists():
        print(f"{a.model} not found: download karpathy/tinyllamas stories260K/stories260K.pt and tok512.model into models/",
              file=sys.stderr)
        return 2
    from opentalas.transformer.flow import run_flow
    from opentalas.transformer.model import load_tokenizer
    c, summary = run_flow(a.model, a.out, lanes=a.lanes, alpha=a.alpha, steps=34 if a.quick else 64,
                          do_synth=not a.quick, n_held=10 if a.quick else 40)
    print("\nGreedy sample from the integer model (== RTL):")
    print(summary["quality"]["sample_golden"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
