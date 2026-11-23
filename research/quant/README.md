# Weight-format study for hardwired chips

How few bits per weight does a hardwired-weight chip need at a given model quality? This directory tests
entropy-coded scalar quantization (ECSQ: randomized Hadamard + uniform grid + GPTQ + per-tensor Huffman)
against NVFP4 / MXFP4 / INT4 and an approximation of Taalas' 3/6-bit scheme. See `REPORT.md` for results.

## Files

| file | what |
|---|---|
| `../../opentalas/ecsq.py` | quantizer library: Hadamard, ECSQ grid, length-limited canonical Huffman, GPTQ, affine grids, 2-D VQ |
| `../../tests/test_ecsq.py` | fast CPU tests for the library |
| `common.py` | data (WikiText-2 parquet via `huggingface_hub`), model loading, Hessian collection, perplexity |
| `run.py` | applies one or more quantization configs to the block linears and evaluates perplexity |
| `plot.py` | writes `ppl_vs_bits.png`, prints the results tables and "bits needed to match" numbers |
| `queue.sh` | the full study in one go |
| `huffman_maxlen.py` / `huffman_maxlen.txt` | cost of capping the Huffman code length (decoder sizing) |
| `results.json` | one record per (model, method label); rerunning a config replaces its record |
| `cache/` | tokenized data and calibration Hessians (git-ignored; ~2.5 GB for Qwen, ~1.2 GB for SmolLM2) |

## Rerun

```bash
uv pip install --python .venv/bin/python pyarrow pandas      # parquet reader; torch/transformers from the system
research/quant/queue.sh                                      # ~3 h on an RTX 3050 Ti (4 GB), ~2 min per config
# or single configs:
.venv/bin/python research/quant/run.py --model qwen2.5-0.5b --configs bf16 nvfp4 "ecsq:alpha=0.67,gptq=1,had=1"
.venv/bin/python research/quant/plot.py
```

The first `run.py` call per model downloads the model, tokenizes WikiText-2 and collects the GPTQ Hessians
(128 x 2048-token segments of WikiText-2 *train*, seed 0) from the full-precision model. Config syntax is in
the `run.py` docstring; `--c4` additionally evaluates perplexity on 128 x 2048 tokens of C4 validation
(out-of-domain check, stored as `ppl_c4`).
