# Etchwise

Etchwise is an open research compiler for **hardwired-weight language-model chips**: chips where the weights of one
model are fixed in mask ROM, in the spirit of Taalas HC1 (Llama 3.1 8B frozen into a single N6 die). The aim is cheap,
low-power consumer chips (a few watts, ~150 tokens/s, 1B-8B models).

It covers the whole path from a Llama-style checkpoint to verified Verilog, plus the models needed to decide whether
such a chip is worth building:

* **Weight format (ECSQ).** A hardwired chip reads its weights in a fixed order, so variable-length codes cost only a
  small serial decoder. Randomized block-Hadamard rotation + a uniform per-row grid + GPTQ on that grid + per-tensor
  length-limited Huffman codes needs **0.33-0.57 fewer bits per weight (9-16 %)** than the best fixed-rate scalar
  format with the same rotation and GPTQ (INT3/INT4 groups, MR-GPTQ-style NVFP4/MXFP4) at equal perplexity, on
  Qwen2.5-0.5B/1.5B and SmolLM2-360M (3 seeds, std <= 0.02 bits). Zero-shot accuracy is at least as good as the
  fixed-rate formats at equal perplexity. With the embedding/LM head coded the same way: about 3.2 bits per parameter
  all-in at the quality of a rotated 3/6-bit mix.
* **Compiler and RTL.** `etchwise transformer` emits a parameterized core (`ot_core`: microcode sequencer, Huffman-decoding
  matvec lanes, vector unit, ROM images) and checks it **bit-exact** against an integer golden model in CXXRTL
  simulation (stories260K, stories15M, SmolLM2-135M). Per-token dynamic activation scales keep the integer core within
  1.4 % of float+ECSQ perplexity on SmolLM2-135M.
* **Chip model.** Area, yield, cost (with and without NRE) and power across nodes and ROM-cell corners. Central estimate
  for an 8B chip at N6, 150 tokens/s, int8 KV cache in LPDDR5X: about 536 mm², about $190 per chip before NRE, about
  5.3 W. The same model configured like HC1 lands at 617-1,034 mm² against HC1's ~815 mm² (a consistency check, not a
  validation).
* **ROM cells.** DRC-clean SKY130 layouts and SPICE runs of binary and multi-bit "one-hot" via-programmed ROM cells:
  multi-bit cells give at most 1.35x per bit.

Paper: `research/paper/` (build with `tectonic -X compile main.tex`). Detailed reports, with every number and its
assumptions: `research/quant/REPORT.md` (weight formats), `research/hw/REPORT.md` (area/cost/power),
`research/transformer/REPORT.md` (core and RTL), `research/circuit/REPORT.md` (ROM cells), `research/review/REVIEW.md`
(an independent critique and how each point was addressed).

## Quickstart

```bash
uv venv --system-site-packages --python /usr/bin/python3 .venv      # needs numpy/torch from the system
uv pip install --python .venv/bin/python yowasp-yosys pytest
uv pip install --python .venv/bin/python -e .
.venv/bin/pytest -q                                                 # unit tests + bit-exact RTL simulation

# chip estimate: 8B model, stream-ROM, ECSQ at 2.78 bits/weight
.venv/bin/etchwise estimate --config examples/configs/llama-3.1-8b.json --nodes N6,28nm --arch stream-rom \
    --bpw 2.78 --tps 150 --kv lpddr --kv-bits 8 --context 4096 --max-die 858

# transformer -> Verilog -> CXXRTL check (models/ is git-ignored; see "Reference: transformer core")
.venv/bin/etchwise transformer --model models/stories260K.pt --out build/stories260k
```

The weight-format experiments need a GPU; see `research/quant/README.md`.

## Repository map

| path | what |
|---|---|
| `etchwise/ecsq.py`, `formats.py` | quantizers: ECSQ, Hadamard, GPTQ, Huffman, NVFP4/MXFP4/INT, 2-D VQ |
| `etchwise/transformer/` | Llama-style core: quantizer, microcode, golden model, Verilog generator, simulation, synthesis |
| `etchwise/arch/` | stream-ROM lanes (Verilog + reference models), ROM cell model, chip area/cost/power model |
| `etchwise/estimate.py`, `nodes.py`, `chiplet.py` | process nodes, die/yield/cost, chiplet partitioning |
| `etchwise/{frontend,golden,rtl,sim,synth}.py` | the original fully unrolled MLP flow |
| `research/` | experiments and reports (quant, hw, transformer, circuit, review) and the paper |
| `tests/` | unit and RTL tests |

## Reference: the unrolled MLP flow (`etchwise compile`)

### Files

```
frontend.py  model -> ir.MLP (float)            formats.py  MXFP4 / NVFP4 / int4 quantizers
golden.py    build_hw(): quantize, calibrate, integer constants; bit-exact integer reference
rtl.py       HWModel -> design.v (+ manifest.json, hw.npz)   sim.py   yosys write_cxxrtl + g++ harness
synth.py     yosys synth+abc -> gate counts -> transistors   nodes.py / estimate.py / chiplet.py  LLM-scale model
```

Generated design ("unrolled hardwired"): one Verilog module per layer, registered outputs with a valid bit,
top module `etchwise_top(clk, rst, in_valid, in_vec, out_valid, out_vec)`. Throughput 1 inference/clock,
latency = number of layers. Every weight is a constant in the netlist: zero weights emit nothing, a weight
`m` in {1,2,3,4,6,8,12} becomes shift/add of the input. Per neuron and block, inputs are grouped by |m| and sign,
`P = (s1 + 2 s2 + 4 s4 + 8 s8) + 3 (s3 + 2 s6 + 4 s12)`. Block scale and the requant multiplier are
canonical-signed-digit shift/add networks (a single shift for MXFP4 scales; a few adders for NVFP4). No `*` is emitted.
All wire widths are sized from exact worst-case bounds (`golden.layer_widths`), so nothing can overflow.

### Arithmetic spec (golden.py == rtl.py, bit-exact)

* Formats: FP4 E2M1 grid {0,.5,1,1.5,2,3,4,6} with sign, round-to-nearest, ties to even grid index, saturate at 6.
  Element codes are integers `m = 2*value` in {0,+-1,+-2,+-3,+-4,+-6,+-8,+-12}.
  MXFP4: blocks of 32 along the input dim, E8M0 scale `2^k`, `k = floor(log2 amax) - 2`; 4.25 bits/weight.
  NVFP4: blocks of 16, E4M3 block scale (bias 7, max 448, subnormals, no inf), FP32 per-tensor scale
  `amax/(6*448)`; 4.5 bits/weight. `int4` per-block symmetric (fp16 scale) is a float-only baseline.
* Input: `x = clamp(rint(x_real/in_scale), -128, 127)`, `in_scale = max|calib|/127`.
* `P_jb = sum_i m_ji x_i`; `S_jb = round(scale_jb * 0.5 * 2^F)` (F=16; the 0.5 is because m = 2*value; NVFP4 folds the
  global scale in); `B_j = round(bias_j/in_scale * 2^F)`; `A_j = sum_b P_jb S_jb + B_j`.
* Hidden layers: `y_j = clamp((A_j*M + (1 << (sh-1))) >>> sh, lo, 127)`, `lo = 0` with ReLU. `M < 2^16`, `sh >= 1` chosen so
  `M/2^sh ~ in_scale/(out_scale 2^F)`; `out_scale` = 99.9th percentile of calibration activations / 127.
* Final layer: raw wide signed `A_j` (real logit = `in_scale * A_j / 2^F`).

### Results (digits MLP 64-32-10, see build/digits/report.md after `etchwise demo`)

See the demo output: accuracy for float / dequantized / hardware-integer paths, bit-exact RTL match counts, gates,
transistors and per-node area. Headline finding: the naive fully unrolled adder-tree design costs **hundreds of
transistors per parameter** (about 310 for MXFP4, 480 for NVFP4 on this MLP), versus roughly 6.6 for Taalas HC1.
Closing that ~50x gap (shared/multiplexed MACs, bit-serial or ROM-like structures, sub-expression sharing across neurons,
hand-optimised cells) is the main R&D problem; `--tpp measured` shows what the estimator gives with this repo's number.

## Reference: estimator model

`estimate.py`: exact parameter counts from the HF config (GQA attention, gated/ungated MLP, norms, tied embeddings;
Llama-3.1-8B = 8.03B, Llama-3.2-1B = 1.24B). Weight area = params x transistors/param / density. `taalas-anchor` =
53e9 / 8.03e9 = 6.6 tr/param at 4 bits, scaled linearly with bits/4 (assumption). KV-cache is SRAM (bitcell x 1.6 array
overhead), sliding-window layers (Gemma 3) are handled. A 1.10 factor covers IO/clock/control. Murphy yield, standard
dies-per-wafer formula, cost per good die, packaging (`$8 + $0.03/mm2` per die), NRE = full mask set x number of distinct die
designs (`--custom-mask-frac` models only re-spinning metal layers for extra dies), unit cost incl. NRE amortisation.
`chiplet.py` pipeline-partitions embedding, layers and LM head into contiguous dies under the max die area (greedy minimum
count then binary-search balancing); stages larger than a die are tensor-sliced. Tied embeddings are stored once, in the
`embed+head` stage. Node numbers live in `nodes.py` (every number is a labelled rough estimate).

## Reference: stream-ROM architecture (`etchwise/arch/`)

An alternative to the unrolled design: weights live in mask ROM (1 transistor site per stored bit, or a
"one-hot" cell storing b bits per transistor) and are streamed out once per token, in a fixed order, through
small compute lanes. The fixed order allows entropy-coded (variable-length) weights. Pieces:

* `arch/lanes.py`: Verilog generators + bit-exact Python models for NVFP4, ECSQ (canonical-Huffman decoder + int
  MAC), fixed-length int MAC and 2-D VQ LUT lanes; CXXRTL simulation (`tests/test_arch_lanes.py`) and Yosys synthesis
  (`research/hw/run_lanes.py` -> `research/hw/lane_synth.json`).
* `arch/rom.py`: ROM cell area per node/corner (cpp x metal-pitch scaling, calibrated on Ankhdjet/BitROM).
* `arch/stream_rom.py`: chip model (ROM + KV SRAM or LPDDR + lanes + attention + misc) feeding the same die/yield/cost code.

```bash
.venv/bin/etchwise estimate --config examples/configs/llama-3.1-8b.json --nodes N6,28nm --arch stream-rom \
    --bpw 2.78 --tps 150 --kv lpddr --kv-bits 8 --context 4096 [--embed-bpw 8] [--cell binary|onehot --cell-bits 3] \
    [--corner central|opt|pess|sky130_1l|sky130_2l] [--eng-nre USD]   # central = primary; the others are sensitivities
```

Findings, assumptions and uncertainty bounds are in `research/hw/REPORT.md`. Headline: at consumer speeds compute is
negligible and area is ROM bits x ROM cell area, so bits/weight and the (poorly known, +-2.5x) ROM cell area decide everything.
The estimator reports cost without NRE, with mask NRE and with an assumed engineering NRE, a 10k/100k/1M volume sweep, and
an assumed-constant power model (W, J/token); embeddings / LM head default to 8 bits.

## Reference: transformer core (`etchwise/transformer/`)

A Llama-style decode step (RMSNorm, RoPE, GQA, SwiGLU, KV cache) compiled to an `ot_core` RTL design: weights as
per-lane canonical-Huffman bitstreams (ECSQ, one shared code table) in mask-ROM modules, a small sequential
processor (microcode sequencer, L-lane ECSQ matvec engine reusing `arch/lanes.py`, vector unit for FWHT / RMSNorm /
RoPE / softmax / SiLU), and RAM modules for activations and the int8 KV cache.

```bash
# models/ (gitignored): stories260K.pt + tok512.model from HF karpathy/tinyllamas (stories260K/), and
# TinyStoriesV2-GPT4-valid.txt from roneneldan/TinyStories (calibration + held-out text)
.venv/bin/etchwise transformer --model models/stories260K.pt --out build/stories260k [--lanes 4] [--alpha 0.55]
.venv/bin/python examples/stories260k_demo.py --quick
```

Files: `model.py` (float reference + torch check), `quantize.py` (rotation, GPTQ-ECSQ, shared Huffman code),
`golden.py` (bit-exact integer model, fixed-point spec in its docstring), `program.py` (microcode + ROM images),
`rtl.py` (Verilog generator), `sim.py` (CXXRTL vs golden), `synth.py` (Yosys, storage bits separate).
Results and limitations: `research/transformer/REPORT.md`.

## Limitations

* **No silicon.** Areas, costs and power are models with stated assumptions; the ROM cell area at FinFET nodes is the
  dominant uncertainty (8.5x between the optimistic and pessimistic corners at N6). See `research/hw/REPORT.md`.
* **Model sizes.** Quality results cover Qwen2.5-0.5B/1.5B and SmolLM2-360M; RTL is verified up to SmolLM2-135M.
  8B quality is not yet measured (`research/quant/cloud8b/` is a ready-to-run kit).
* Transistor counts come from a generic-gate Yosys run with a textbook cell table, not a standard-cell flow; no timing,
  place and route.
* The design point is one user at ~150 tokens/s. Batch serving and long-prompt prefill are not modelled.
* A ROM defect desynchronises a variable-length stream until the next row start; ECC/sync and redundancy are not modelled.
* RTL simulation uses 2-state CXXRTL; compiling the CXXRTL model for large designs takes minutes.

## Roadmap

1. 8B evaluation (Llama-3.1-8B, Qwen2.5-7B) and trellis-codebook baselines (QTIP / QuIP#).
2. Standard-cell implementation of the ECSQ lane (OpenROAD + an open PDK): timing, power.
3. ROM macro with ECC / stream resync, and a small test chip.

## License

Copyright (c) 2026 Dilnawaz Hossain Asrafi.

This repository (code, reports, layouts and paper sources) is licensed under the
[PolyForm Noncommercial License 1.0.0](LICENSE). It is free for personal use, research, education, and use by
non-profit and government organisations. **Any commercial use needs a separate written license from the author**:
contact dilnawazhossain@gmail.com.

If you use this work in research, please cite the paper (`research/paper/`).
