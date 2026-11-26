# Cloud kit: the key quantization subset on Qwen2.5-7B and Llama-3.1-8B

Not run yet. This kit runs, on one rented A100-80GB or H100-80GB, the subset of the study that the
review asks for at the 8B scale.

| what | configs |
|---|---|
| references | BF16; NVFP4 RTN |
| fair fixed-rate baselines | NVFP4 + Had16 + GPTQ (MR-GPTQ-style); INT3 g64 + Had + GPTQ; 3/6-bit mix g64 + Had + GPTQ |
| ECSQ + Had + GPTQ sweep | alpha 0.39 / 0.47 / 0.55 / 0.67 / 0.81 (about 3.5 to 2.45 bpw) |
| hardware arithmetic (M2) | ECSQ at the alpha that matches the rotated 3/6 mix: W only; KV8; static A8 (RTL max rule); static A8 with int16 down_proj input + KV8; MSE-scale A8 + KV8; dynamic per-token A8 + KV8 (max-rule or MSE KV scales) |
| zero-shot tasks (M4) | ARC-e, ARC-c, HellaSwag, PIQA, WinoGrande (full sets) for BF16, NVFP4 RTN, NVFP4 + Had + GPTQ, INT3 g64 + Had + GPTQ, 3/6 + Had + GPTQ, matched ECSQ |

Each run gives WikiText-2 and C4 perplexity, bits to match against every fixed-rate format, and the
A8/KV8 and zero-shot tables.

## Run

```bash
git clone <this repo> && cd OpenTalas
python3 -m venv .venv && .venv/bin/pip install torch transformers safetensors huggingface_hub pandas pyarrow numpy matplotlib pytest
export HF_TOKEN=hf_...            # only needed for meta-llama/Llama-3.1-8B (accept the licence on the Hub first)
research/quant/cloud8b/run_8b.sh  # both models; MODELS="qwen2.5-7b" for the ungated one only
```

- **Token.** It is read from the environment only. Nothing in the repo stores it.
- **Without a token** the Llama model is skipped.
- **Outputs:**
  - `cloud8b/results_<model>.json`, `cloud8b/tasks_<model>.json`;
  - logs in `cloud8b/logs/`;
  - a markdown summary on stdout (`summarize.py`).
- **Re-running** is safe:
  - each config is replaced by its label;
  - Hessians and tokenized data are cached in `research/quant/cache/<model>/`.
- **The matched alpha** is set automatically (`match_alpha.py`) from the sweep. Override it with `ALPHA_MATCH=0.6`.

## How it works
The kit uses the same code as the 1.5B scale check (`research/quant/big.py`), with `--model qwen2.5-7b` or
`--model llama-3.1-8b`:
- the model is held in CPU RAM and processed layer by layer on the GPU;
- calibration is 64 × 2048 tokens of C4 train plus 64 × 2048 of WikiText-2 train;
- the Hessians are stored compactly (fp16 Cholesky factor).

Llama-3.1-8B has an untied LM head. With `ealpha` set, only the LM head gets ECSQ; the input embedding stays 8-bit.

## Resources (estimate)
These estimates scale the timings measured for Qwen2.5-1.5B with the same code on the RTX 3050 Ti laptop GPU
(4 GB, 30-50 W) by parameter count: ×4.9 for Qwen2.5-7B, ×5.2 for Llama-3.1-8B. An A100 is then assumed to be 5x
and an H100 8x faster than the laptop.
- **The speedups are deliberately conservative.** The flow is layer by layer, GPTQ is a Python loop over column
  blocks, and data moves over PCIe.
- **On compute alone**, an A100 is about 15x the laptop GPU.

| step (per model) | 1.5B measured (laptop) | 8B on the laptop, scaled | A100 (÷5) | H100 (÷8) |
|---|---:|---:|---:|---:|
| Hessians (128 × 2048 tokens), compact storage | 10-12 min | ~1.0 h | 12 min | 8 min |
| 10 weight-only configs: quant 140-320 s + WikiText-2 / C4 eval 200 s each | ~65 min | ~5.5 h | 1.1 h | 0.7 h |
| A8/KV8 at the matched point: 1 quant + 7 evals (110-200 s each) | ~20 min | ~1.8 h | 22 min | 14 min |
| zero-shot, 6 configs, full sets (≈ 16.7k documents, ~18 min each at 1.5B) | ~2.1 h | ~11 h | 2.2 h | 1.4 h |
| **total per model** | ~3.5 h | ~19 h | **~4 h** | **~2.5 h** |

**Both models: about 8 A100-hours or 5 H100-hours. Budget 10-12 GPU-hours** to cover the downloads and one rerun.
At typical 2026 on-demand prices that is about USD 15-30.

| resource | need |
|---|---|
| GPU memory | Under 24 GB is used. The largest pieces are the down_proj Hessian (18944² fp32 = 1.4 GB for Qwen-7B), GPTQ buffers, and about 2 GB of hidden states for 128 × 2048 calibration tokens. An 80 GB card is ample. |
| CPU RAM | ≥ 64 GB recommended. The bf16 model is kept in RAM (15-16 GB), plus about 16 GB of page cache for the mmapped safetensors and the LM-head work buffers. 32 GB is tight. |
| disk | ≥ 100 GB free. Weights: 15 GB (Qwen2.5-7B) + 16 GB (Llama-3.1-8B). Compact Hessians: about 11 GB for Qwen-7B (28 × 0.40 GB) and 8 GB for Llama-8B (32 × 0.26 GB). Plus C4 shards (about 1 GB) and the Python environment (about 6 GB). |

## Caveats
- `big.py` was written for a 4 GB GPU, so on an 80 GB card it is far from optimal. Most of the time goes to
  moving one layer at a time, and the GPU is mostly idle.
- Keeping the whole model on the GPU would be several times faster. The kit keeps the tested code path
  instead.
- The zero-shot scorer (`research/quant/tasks.py`) uses lm-evaluation-harness prompts and metrics but is our
  own code.
  - To compare with published numbers, also run `lm_eval` on the BF16 model.
- The hardware-arithmetic simulation models int8 activations at linear inputs and the int8 Q/K/V. Softmax,
  norms and the residual stream stay in floating point.
