#!/usr/bin/env bash
# One-command run of the review's key quantization subset on a rented single A100-80GB / H100-80GB.
#
#   HF_TOKEN=hf_... research/quant/cloud8b/run_8b.sh                 # both models (Llama needs the token)
#   MODELS="qwen2.5-7b" research/quant/cloud8b/run_8b.sh             # ungated model only, no token needed
#   ALPHA_MATCH=0.62 research/quant/cloud8b/run_8b.sh                # override the A8/KV8 + tasks ECSQ point
#
# Writes research/quant/cloud8b/results_<model>.json and logs/; see README.md. Safe to re-run: every config is
# replaced by label, Hessians and tokenized data are cached under research/quant/cache/<model>/.
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT=$(pwd)
PY=${PY:-$ROOT/.venv/bin/python}
MODELS=${MODELS:-"qwen2.5-7b llama-3.1-8b"}
ALPHA_MATCH=${ALPHA_MATCH:-auto}
TASKS="arc_easy arc_challenge hellaswag piqa winogrande"
OUT=$ROOT/research/quant/cloud8b
mkdir -p "$OUT/logs"

if [ ! -x "$PY" ]; then
  python3 -m venv "$ROOT/.venv"
  PY=$ROOT/.venv/bin/python
  "$PY" -m pip install -q torch transformers safetensors huggingface_hub pandas pyarrow numpy matplotlib pytest
fi
# Gated models: the token is read from the environment only (never written to disk by this script).
if [ -n "${HF_TOKEN:-}" ]; then export HF_TOKEN; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for M in $MODELS; do
  if [ "$M" = "llama-3.1-8b" ] && [ -z "${HF_TOKEN:-}" ]; then
    echo "skipping $M: set HF_TOKEN (and accept the Llama 3.1 licence on huggingface.co)"; continue
  fi
  R=$OUT/results_$M.json
  B="$PY research/quant/big.py --model $M --results $R"
  echo "== $M  (log: $OUT/logs/$M.*.log)"
  # 1. weight-only perplexity: references, fixed-rate rotated GPTQ baselines, ECSQ alpha sweep (5 points)
  $B --configs bf16 "nvfp4" "fp4:fmt=nv,gptq=1,had=1,hb=16" "affine:bits=3,group=64,gptq=1,had=1" \
     "mix36:gptq=1,group=64,had=1" \
     "ecsq:alpha=0.39,gptq=1,had=1" "ecsq:alpha=0.47,gptq=1,had=1" "ecsq:alpha=0.55,gptq=1,had=1" \
     "ecsq:alpha=0.67,gptq=1,had=1" "ecsq:alpha=0.81,gptq=1,had=1" 2>&1 | tee "$OUT/logs/$M.ppl.log"
  # 2. alpha at which ECSQ matches the rotated 3/6 mix (log-ppl interpolation over the sweep)
  A=$ALPHA_MATCH
  if [ "$A" = "auto" ]; then
    A=$("$PY" research/quant/cloud8b/match_alpha.py "$R" "$M")
  fi
  echo "   ECSQ alpha matching 3/6 + Had + GPTQ: $A"
  # 3. hardware arithmetic at the matched point: KV8 only, static A8 (RTL rule), static A8 with an int16 down_proj input
  #    + KV8, MSE-scale A8 + KV8, dynamic per-token A8 + KV8, MSE per-head KV scales
  $B --no-c4 --configs "ecsq:alpha=$A,gptq=1,had=1" --a8 none+kv static "static;down_in=s16+kv" "mse;down_in=s16+kv" dyn+kv none+kvmse dyn+kvmse \
     2>&1 | tee "$OUT/logs/$M.hw.log"
  # 4. zero-shot tasks (full sets) for the key formats
  $B --no-c4 --results "$OUT/tasks_$M.json" --tasks $TASKS --configs bf16 nvfp4 "fp4:fmt=nv,gptq=1,had=1,hb=16" \
     "affine:bits=3,group=64,gptq=1,had=1" "mix36:gptq=1,group=64,had=1" "ecsq:alpha=$A,gptq=1,had=1" \
     2>&1 | tee "$OUT/logs/$M.tasks.log"
done
"$PY" research/quant/cloud8b/summarize.py "$OUT"
