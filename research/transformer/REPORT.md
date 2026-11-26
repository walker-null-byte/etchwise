# OpenTalas transformer flow: stories260K to ot_core RTL

Karpathy stories260K (Llama: RMSNorm, RoPE, GQA 8/4, SwiGLU, dim 64, 5 layers, head_dim 8, hidden 172, vocab 512,
tied embeddings in the checkpoint). Code: `opentalas/transformer/`. Reproduce:
`opentalas transformer --model models/stories260K.pt --out build/stories260k` (about 21 min: compile 2, quality 6,
sim 1, Yosys 7).

## 1. Pipeline

1. **Float reference** (`model.py`): numpy float64 decode step with KV cache. It matches an independent torch
   full-sequence implementation to below 1e-4 on logits.
2. **Quantization** (`quantize.py`):
   - Norm gains are folded into the next linear's columns.
   - The wo columns also absorb the per-head V and attention-output scale.
   - The columns are zero-padded (w2: 172 to 192, about 12% extra ROM on w2) and rotated with a randomized block
     Hadamard of block 64.
   - Each row gets a step of alpha times its standard deviation, stored as an E4M3 byte relative to an fp32 tensor scale.
   - GPTQ runs on that uniform grid with rotated Hessians from 38k calibration tokens (150 TinyStories stories),
     giving integer codes clipped to ±31.
   - One shared canonical Huffman code is built from the global histogram (17 symbols, lmax 12). This gives a single
     hardware decoder table; versus per-tensor codes it costs 0.009 b/w.
   - The LM head is quantized separately as ECSQ; the embedding is stored 8-bit per row with a u16 row multiplier.
3. **Scales:** float intermediates over the calibration set set the static scales. The QUANT shifts of the 21
   rotation sites are then calibrated against the integer golden model itself (iterated 3 times).
4. **Golden** (`golden.py`): integer interpreter of the microcode program on numpy int64. It is bit-exact with the RTL.
5. **RTL** (`rtl.py`): `ot_core` generated from the program (section 4). Sim: CXXRTL via `sim.py`. Synthesis: Yosys,
   with ROM and RAM modules as blackboxes.

## 2. Fixed-point spec

| Item | Format and rule |
|---|---|
| RES (residual) | int16, real = RES/2^10 (RES_FRAC chosen from calibration max 17.3, capped at 10). Saturating add. |
| Embedding | int8 q and u16 M_r: RES = sat16((q*M_r + 2^(SH-1)) >> SH) |
| NORM | ss = sum x^2 (int40); m = (ss>>6) + eps, eps = max(1, round(1e-5 * 2^(2*10))) = 10. rsqrt: normalise m to Q16 mantissa in [1,4) with even exponent e2; 192-entry LUT (Q16); one Newton step r1 = r0(3 - m' r0^2)/2. Output y = sat20((x*r1 + 2^(s-1)) >> s), s = 9 + e2/2: Q7, unit RMS = 128. Gain folded, so no gain multiply. |
| T (vector scratch RAM) | int20 saturating (±(2^19-1)), 1024 words |
| FWHT | 1-bit-per-channel random sign, then unnormalised ±1 butterflies on 64-point blocks (1 or 3 blocks), saturating at int20. Normalisation is a shift folded into the QUANT shift and the row constants. |
| QUANT | XQ = sat127((T + 2^(sh-1)) >> sh), int8 matvec input; sh in {6,7,8,9} per site, calibrated |
| Matvec | q (int6, Huffman) x XQ (int8), L=4 lanes, accumulator int28, one output row at a time |
| Row requant | y = sat_ob((acc * m4 * Mt + 2^(S-1)) >> S), where (m4, she) come from the E4M3 row-step byte, S = SH - she, Mt is u16 in [2^14, 2^16), SH in [15, 63], ob = 8 / 16 / 20 / 24 bits per op |
| q, k | int20 from the matvec at scale s16, then RoPE (Q14 cos/sin ROM, 256x4 entries): out = sat127((a*c - b*s + rnd) >> (14+6)); the int8 scale is set per layer (q) or per layer and KV head (k) |
| v | int8 straight into VC, per layer per KV head scale (max 120/1.1) |
| KV cache | int8 KC and VC, address ((l*ctx + pos)*32 + kvh*8 + j) |
| Scores | s = q.k (int, up to 2^17); z = sat20((s*Ma + 2^(Sa-1)) >> Sa) in log2 units, Q8 (Ma is u16, in [2^14, 2^15)) |
| Softmax | d = zmax - z; p = EXP2[d & 255] >> min(d>>8, 31), with EXP2 Q15 (256-entry LUT) |
| Reciprocal | S = sum p; normalised Q16 mantissa; 128-entry LUT q0; one Newton step q1 = q0(2 - m q0) |
| Probabilities | p8 = min(255, (p*255*q1 + 2^(15+e)) >> (16+e)): uint8, sums to about 255 |
| p.V | acc int32; O = sat20((acc + 4) >> 3) |
| SiLU | w1 output scale fixed at 64 LSB per unit; 1024-entry LUT on [-8,8) (Q8 out); x >= 8 gives 4*h1; x < -8 gives 0 |
| Gate | g = sat20((silu_q8 * h3 + 2^(shg-1)) >> shg), h3 int16 at a calibrated scale; padded 172 to 192 with zeros |
| Logits | int24: 4096 LSB per unit; argmax with strict > (first max wins) |

## 3. Quality (held-out: 40 TinyStories stories, 7,960 tokens)

| Model | b/w (blocks + head) | Perplexity |
|---|---:|---:|
| float | - | 3.536 |
| float + ECSQ alpha=0.55 (shared Huffman: 3.018 b/w, 3.128 with row steps) | 3.018 | 4.773 |
| **integer golden (= RTL)** | 3.018 | **4.918** (1.030x float+ECSQ) |

Next-token top-1 agreement, teacher-forced on 6 float-greedy 200-token continuations (1,268 tokens):

| Comparison | Agreement |
|---|---:|
| ECSQ-float vs float | 0.817 |
| golden vs float | 0.811 |
| golden vs ECSQ-float | 0.948 |

alpha sweep (float+ECSQ, same held-out set; b/w without and with row steps):

| alpha | b/w | b/w with steps | Perplexity |
|---:|---:|---:|---:|
| 0.39 | 3.472 | 3.582 | 3.983 |
| 0.47 | 3.220 | 3.330 | 4.295 |
| 0.55 | 3.018 | 3.128 | 4.773 |
| 0.67 | 2.728 | 2.838 | 5.852 |
| 0.55, RTN (no GPTQ) | - | - | 6.159 |

Tiny models are much more quantization-sensitive than the 0.36-0.5B models in research/quant: matching the
4-bit-class quality would need alpha near 0.3 or below, which means at least 3.7 b/w. At alpha=0.55 the degradation
is visible in samples (e.g. "a big box with a speed blue on the grass"). The 3% golden-vs-ECSQ gap was not broken
down by source (8-bit probabilities, SiLU LUT resolution, Q7 norm output).

## 4. RTL ("ot_core")

- **Interface:** `clk, rst, start, token_in[8:0], pos_in[8:0]` give `done, token_out[8:0]` (argmax). Under
  `OT_DEBUG` there is also a single-step mode, a RES/T/XQ/KC/VC/logits debug read port and `dbg_pc` (omitted from
  the synthesised variant).
- **ot_seq:** microcode ROM (202 ops x 77 bits) and a pc sequencer.
- **ot_mv (matvec engine):**
  - 4 lanes, instantiating `arch/lanes.py`'s `ot_ecsq_lane` and `ot_huffdec`, which are bit-exact with `DecModel`.
  - Per-lane weight ROM pointers: the fixed order means no addresses in the microcode; pointers auto-increment on
    the decoder's fetch.
  - An E4M3 row-scale ROM, a row counter and the requant stage.
  - Outputs go to T, VC or a running argmax.
- **ot_vu (vector unit), one element per cycle:** EMBED, NORM, FWHT, QUANT, ROPE, ATTN (score, running max, exp2,
  sum, reciprocal, p8, p.V), SILU and ADD.
- **ROMs** (blackbox, `$readmemh`): ucode, scale, emb, embm, sign, cossin, exp2, recip, rsqrt, silu and the 4 weight
  streams.
- **RAMs** (blackbox, asynchronous read; a real macro would add a cycle of latency): RES 64x16, T 1024x20, XQ 192x8,
  KC and VC 40,960x8 each at ctx=256.

## 5. Simulation (CXXRTL vs golden)

64 consecutive decode steps, a 5-token prompt then greedy continuation. Every step matches on `token_out`, all 512
logit values (64/64) and the KV rows for all 5 layers (64/64). A single-step trace of the first 60 ops at step 9
matches on RES, T and XQ after every op. The core takes 94k-142k cycles per token as context grows (118k average;
about 66k matvec plus attention at ctx up to 64).

## 6. Synthesis (Yosys generic gates, repo cell table; ROM and RAM as blackboxes)

| Block | Gates | Flops | Transistors | of which FF |
|---|---:|---:|---:|---:|
| sequencer | 93 | 39 | 1,606 | 1,296 |
| matvec engine (4 lanes + requant + stream control) | 9,585 | 321 | 71,272 | 10,274 |
| - of which 4 lanes (4 decoders + int MAC + acc) | 3,213 | 192 | 27,408 | 5,888 |
| - one Huffman decoder | 263 | 41 | 3,072 | 1,262 |
| vector unit | 41,542 | 194 | 267,282 | 4,772 |
| top minus sum of blocks (mux glue, cross-module folding) | - | - | -14,238 | - |
| **Total logic** | 48,889 | 553 | **325,922** | 16,318 |

Storage is counted separately.

- **RAM** (ctx 256): res 1,024 b, T 20,480 b, XQ 1,536 b, KC 327,680 b, VC 327,680 b; total 678,400 bits.
  - KV at ctx 512 would be 1,310,720 b.
  - At 6T/bit the RAM is 4.07M transistors; as flop register files it would be 16.3M.
  - So storage, not logic, dominates the transistor count unless KV goes off-die or is shrunk.
- **ROM:**

  | Table | Bits |
  |---|---:|
  | weights (4 lane streams, incl. padding) | 802,080 |
  | embedding | 262,144 |
  | scales | 28,096 |
  | ucode | 15,554 |
  | cossin | 32,768 |
  | silu | 16,384 |
  | embm | 8,192 |
  | sign | 4,032 |
  | exp2 | 4,096 |
  | recip | 2,048 |
  | rsqrt | 3,264 |
  | **Total** | **1,178,658** |

## 7. Comparison with the stream-ROM estimator assumptions (research/hw)

- **ECSQ lane:**
  - The estimator's measured ECSQ lane (W=4, 63-symbol code) is 31.6k transistors, or 7,892 per weight/clock.
  - Here the lanes alone are 27.4k transistors, or 6,852 per weight/clock. The decoder is smaller because the
    alphabet is 17 symbols, not 63 (3,072 vs 4,130 per decoder).
  - The lane assumption holds.
- **Requant and control, "amortised and excluded" in the estimator:**
  - The estimator excludes per-row requant (E4M3 scale, a 28x4x16-bit product, shift, clamp), stream pointers and
    row control.
  - At K=64-192, with only 16-48 cycles per row, this costs 43.9k transistors, 62% of the matvec engine and 1.6x
    the lanes themselves.
  - For 4k-14k-wide LLM rows the amortisation assumption is fair. For a tiny model it is not.
- **Attention:**
  - The estimator prices attention as a separate int8 MAC array (mac_int8, 2.8-4.0k tr per MAC/clock).
  - Here attention is a 1-MAC/cycle sequential datapath inside the vector unit. It is not separable in the netlist.
  - Its throughput is only about 8 cycles per score and 8 per p.V element, so it is the dominant cycle cost at
    longer context.
- **"Misc 10%":**
  - Everything that is not lanes or attention MACs (vector unit, sequencer, requant) is 298k of 326k transistors,
    about 11x the lane transistors, not 10%.
  - This is mostly a small-model effect. The vector unit's size is roughly independent of model size (it scales
    with dim), while lane count scales with weights x tok/s.
  - For an 8B model the same vector unit would be well under 1% of the lane array.
  - For stories260K it is also unoptimised: about a dozen unshared multipliers and wide shifters; time-multiplexing
    one multiplier would likely cut it several-fold.
- **Where the area goes at this scale:** weights ROM 0.8M bits (1T/bit in a mask ROM, about 0.8M
  transistors-equivalent), logic 0.33M transistors, and KV SRAM 4.1M transistors at ctx 256. At this size the KV
  cache dominates the die, not the weights.

## 8. Limitations

- **Verified model:** sections 1-8 are the original stories260K-only core; the core is now parameterised and was also
  verified on stories15M and on random GQA / head_dim != 8 / non power-of-two configs (section 9, which also lists the
  remaining limitations).
- **Timing:** no timing, place and route or power. Transistor counts come from a generic gate mapping.
- **Memory model:** memories have asynchronous reads; in simulation, arrays are padded to a power of two.
- **Simulation:** 2-state CXXRTL.
- **Performance:** throughput is not optimised (118k cycles per token).
- **Quality:** quality at alpha=0.55 is visibly degraded; GPTQ was calibrated non-sequentially; the first-order
  fixed-point choices were not individually ablated.
- **Quantization:** a shared Huffman table costs 0.009 b/w versus per-tensor tables.
- **Memory sizing:** the KV depth (ctx 256 default, not 512) and the debug-only logits RAM are sim conveniences.

## 9. Generalized core (any Llama-style config), shared-multiplier vector unit, stories15M

Sections 1-8 describe the first, stories260K-only core.  This section describes what changed in `opentalas/transformer/`
(commits "Generalize ot_core ..." and "Transformer flow: stories15M-ready options ...") and the results.  The
section-2 fixed-point spec still holds; where a width or constant depended on the model it is now derived (below).

### 9.1 What is parameterised

One object, `program.Layout(cfg, ctx, rot, res_bits, t_bits)`, derives every size; golden, compiler and RTL generator
all read it, so they cannot drift apart.  `rtl.py` templates use `@expr@` placeholders evaluated against the same table.

| Parameter | Where it shows up | Derived widths / constants |
|---|---|---|
| dim, hidden_dim, n_layers | RES RAM depth, NORM / ADD / EMBED loop bounds, T map, FWHT block counts, KV depth | RES address `clog2(dim)`, counters `ci`, KV address `clog2(layers*ctx*kv_dim)`, T address |
| n_heads, n_kv_heads (GQA), head_dim (explicit override allowed; q_dim = heads x head_dim may differ from dim) | ATTN dot-product / output loops, ROPE pairs, K/V row stride `kv_dim`, wo input width | `cj` width; cos/sin ROM address = `pos*(head_dim/2) + pair` (dense, not padded to a power of two) |
| vocab | embedding ROM, LM-head rows, argmax | token / argmax index width `clog2(vocab)`, `rows` field of MV |
| ctx | KV RAM, score buffer in T, position width | `clog2(ctx)`, softmax-sum accumulator width |
| lanes L | lane count, XQ read width, weight ROM per lane | power of two, <= rotation block |
| rot (FWHT block, default 64) | FWHT stages / block count; every matvec input is zero padded to a multiple of `rot` | `nvalid` field: the FWHT first pass zero-fills lanes >= nvalid (replaces zero padding by NORM / ATTN) |
| res_bits, t_bits (defaults 16, 20) | RES and T RAM widths and saturation limits | post-unit limits; NORM accumulator `2(res_bits-1)+clog2(dim)+2` bits |
| rope_theta | cos/sin ROM contents | - |
| nmul (1 or 2) | number of shared multipliers in the vector unit | - |

Everything that was a fixed field in the first version (9-bit tokens / positions / argmax, 8-bit counters, 10-bit T
addresses, `{pos,5'b0}` KV stride, `ci[5:0]==63`, `8'd7` head loops, 3 x 64 rotation blocks, 192-word XQ) is now
derived, as is the microcode word layout (`Layout.fields`, from the largest value each field must hold).  `golden.py`
takes the same limits (`t_lim`, `res_lim`, `nsh`, `rot`, `nvalid`), so it stays in lockstep with the RTL.

Numerical choices that had to change for general dims:

- **RMSNorm mean when dim is not a power of two.**  `m = (sum x^2 >> nsh) + eps` with `nsh = round(log2 dim)` (6 for
  dim 64, 8 for 288, 9 for 576).  The output is then scaled by `sqrt(2^nsh/dim)` (1.0 for dim 64; 0.943 for 288 and 576).
  The compiler folds that constant into the next matvec requantisation constant (`Layout.norm_c`) and rescales eps by
  `dim/2^nsh`.  No divider or extra multiplier is needed.
- **LUT ranges:** none needed changing.  rsqrt works on a normalised mantissa in [1,4) and softmax on log2-domain
  differences, both independent of dim and context; SiLU's range is fixed by the 64-LSB/unit scale of w1's output.
  Accumulators grow instead: NORM sum of squares (38 b at dim 64, 41 b at 288), q.k (`14+clog2(head_dim)+2` b), softmax
  sum, p.V, and the lane accumulator (`clog2(31*127*Kmax)+2` b, 28 b up to K = 4k).
- **RoPE:** theta is a config value.  HuggingFace's rotate-half convention is converted at load time by permuting the
  rows of wq / wk inside each head (q.k is invariant), so the core keeps one pair convention.

### 9.2 Shared-multiplier vector unit

The old vector unit (267,282 transistors, 82% of the logic) instantiated about 16 dedicated multipliers (EMBED, sum of
squares, three rsqrt Newton products, the output product, four for RoPE, q.k, the score scale, two reciprocal products,
the probability product, p.V, SiLU gate) and about ten 40-64-bit shifters / saturators / normalisers.  Now:

- **`mp0` (and `mp1` when NMUL=2): one 26 x 20 signed multiplier.**  Operand muxes feed it from whichever op is active;
  the MAC accumulator is `acc +/- mp0` (sum of squares, q.k, p.V, RoPE cross terms).
- **One post unit:** round-to-nearest arithmetic right shifter plus saturation to {T, RES, int8, uint8} limits (the
  limit is `2^k - 1`, checked with masks instead of comparators).  It serves EMBED, the NORM output, QUANT, FWHT
  butterflies and sign flips (shift 0), RoPE, the score scale, probability normalisation, the p.V output, the SiLU gate
  and ADD.
- **The same shifter does the priority-encode and mantissa normalisation** for the rsqrt (NORM) and the reciprocal
  (softmax), and the exp2 shift, selected by a 2-bit mode.
- K/V row addresses in ATTN come from an incrementing register instead of a multiply; `tok*dim`, `pos*kv_dim` and
  `pos*head_dim/2` are shift-add networks (non-adjacent form) computed once per token in the sequencer.
- Cost in cycles: ROPE takes 4 cycles per pair with NMUL=1 (2 with NMUL=2); every other op has the old cycle count.

stories260K, 4 lanes, same Yosys flow and cell table as section 6 (the "before" column was re-run from the original
commit and reproduces section 6):

| Block | before: gates | before: transistors | NMUL=1: gates | NMUL=1: transistors | NMUL=2: transistors |
|---|---:|---:|---:|---:|---:|
| sequencer | 93 | 1,606 | 92 | 1,572 | 1,572 |
| matvec engine (4 lanes + requant) | 9,585 | 71,272 | 9,603 | 71,406 | 71,406 |
| **vector unit** | **41,542** | **267,282** | **11,484** | **72,572** | **89,816** |
| top minus sum of blocks | - | -14,238 | - | -3,644 | -3,958 |
| **Total logic** | 48,889 | **325,922** | 20,405 | **141,906** | **158,836** |
| cycles / token (64-step run) | | 118,110 | | 118,590 | 118,110 |

With NMUL=1 the vector unit is 3.7x smaller (-73%) and the whole core 2.3x smaller (-56%) for +0.4% cycles; NMUL=2
(second multiplier, 2 cycles per RoPE pair as before) is 3.0x smaller in the vector unit (-66%) and restores the original
cycle count exactly.  The vector unit is now 51% of the logic (NMUL=1); the matvec engine (per-row requant: wide product and
56-bit shifter) is the next target.  Flop count is unchanged (554).

### 9.3 Tests and bit-exactness

- stories260K: the new golden is bit-identical to the old golden (21-token logits compared exactly from the same
  calibration cache; perplexity 4.918 reproduced), and the RTL vs golden over **64 consecutive decode steps matches on
  token_out, all 512 logits and all KV rows (64/64)**, with a 60-op RES/T/XQ trace at step 9, for NMUL=1 and NMUL=2.
- `tests/test_transformer_param.py`: random configs, golden vs CXXRTL (per-op RES/T/XQ trace, tokens, logits, KV rows):
  (a) dim 48 = 3 x 16, head_dim 12, GQA 4/2, hidden 100, rot 16, L=4, NMUL=1; (b) dim 40, explicit head_dim 20 (q_dim 80),
  rope theta 50000, vocab 300, rot 8, L=8, NMUL=2; (c) dim 48 padded to 64 with rot 32, head_dim 24, hidden 90, L=2, NMUL=2.
  Plus Layout and FWHT unit tests.  `tests/test_transformer_hf.py`: the HF safetensors loader reproduces the
  `transformers` implementation (max logit difference < 1e-4).
- Simulator: ROMs are no longer compiled into the C++ model.  The harness loads `rom_*.bin` into the CXXRTL memories at
  start-up (design built with `-DOT_RT_ROM`) and reads RAM contents directly, so a 15M-weight design builds in 50-63 s.

### 9.4 stories15M (dim 288, 6 layers, 6 heads, head_dim 48, vocab 32000, hidden 768, Llama-2 tokenizer)

Run on CPU: `opentalas transformer --model stories15M.pt --tok tokenizer.model --data TinyStoriesV2-GPT4-valid.txt --out ...
--lanes 16`, default alpha 0.55, rot 64.  288 is not a multiple of 64, so attention / FFN / head inputs are padded to 320
(+11% matvec cycles and weights; `--rot 32` would avoid it).

| Item | Value |
|---|---|
| Weights quantised (block linears + head, including padding) | 16.73 M at 2.981 b/w (one shared 24-symbol Huffman code), 3.005 b/w with row steps |
| Perplexity, 40 held-out TinyStories stories (7,336 tokens) | float **2.992**, float + ECSQ 3.460, **integer golden 3.640** (1.217x float, 1.052x float+ECSQ) |
| Top-1, teacher-forced on 1,246 float-generated tokens | ECSQ-float vs float 0.836, golden vs float 0.820, golden vs ECSQ-float 0.896 |
| RTL vs golden, L=16 | **32 consecutive decode steps (prompt 5 + greedy): token_out, all 32,000 logits and all KV rows match 32/32; 60-op trace at step 9 matches**.  A separate 8-step run also matches 8/8 |
| Cycles / token | 1.259 M at position 0, growing about 3.6 k per position (about 1.37 M at position 31; 1.314 M average over the 32 steps); the 32,000-row head dominates |
| Sim speed (CXXRTL -O1, L=16) | about 0.23 M cycles/s: 8 steps in 37.5 s, 32 steps in 185 s (5.8 s per token); build 50-63 s |
| Synthesis | full Yosys on the real design (L=16), not a scaled estimate; table below |
| Wall clock | compile 453 s (Hessians on 38k tokens, GPTQ, shift calibration), quality 823 s, RTL + ROM images 45-49 s, synthesis 355 s |

Logic, L=16, ROM/RAM blackboxed (same cell table):

| Block | gates | flops | transistors |
|---|---:|---:|---:|
| sequencer | 270 | 85 | 4,040 |
| matvec engine (16 lanes + requant) | 18,619 | 1,058 | 154,294 (lanes alone 100,076) |
| vector unit | 12,177 | 209 | 76,974 |
| top minus sum of blocks | | | -3,418 |
| **Total logic** | 30,432 | 1,351 | **231,890** |

The vector unit grew only 6% (72,362 to 76,974 transistors; the 15M figures were synthesised before a sign-extension fix that moved the 260K vector unit from 72,362 to 72,572, +0.3%, without changing any function at these widths) from dim 64 / 5 layers to dim 288 / 6 layers: its size is set
by datapath widths, not by model size.  Storage (bits): RAM 7.16 M (KV 7.08 M at ctx 256, 42.98 M transistors at 6T/bit),
ROM 124.8 M (weights 49.9 M, embedding 73.7 M, scales 0.40 M, cos/sin 0.20 M).  At this size the KV cache and the
embedding table, not the logic, dominate the die.

### 9.5 SmolLM2-135M (stretch, golden model only)

`opentalas transformer --model <HF dir> --data ... --res-bits 24 --t-bits 24 --n-cal 12 --held 6` loads a HuggingFace Llama
`safetensors` checkpoint (`model.py: load_hf_llama`; gate/up/down = w1/w3/w2, tied embeddings reused as the head, rope_theta
100000, rotate-half RoPE converted by permuting wq / wk rows) and runs the same compile + golden evaluation.  No RTL was
generated or simulated for it (flow stops after quality).  The loader's float model matches `transformers` to 4.7e-5 on
SmolLM2-135M logits (max abs, 12 tokens, logit scale 32) and to 1e-4 on a tiny random model (unit test).

| Item | Value |
|---|---|
| Model | dim 576, 30 layers, 9 heads / 3 KV heads, head_dim 64, hidden 1536, vocab 49152; 134.5 M block + head weights |
| Compile | rot 64 (576 = 9 x 64, no padding), alpha 0.55, 3.019 b/w (3.031 with row steps), 30-symbol shared code, 1117 microcode ops; 714 s with the calibration cache (about 1000 s for Hessians + GPTQ) |
| Calibration / evaluation size | small: 12 calibration stories (2,351 tokens), 6 held-out stories (1,113 tokens) because the numpy float model needs about 0.3 s per token; read the perplexities as indicative |
| Perplexity (1,113 tokens) | float 8.326, float + ECSQ 10.537, **integer golden 14.400** (1.37x float+ECSQ, 1.73x float) |
| Top-1 on 92 float-generated tokens | ECSQ-float vs float 0.717, golden vs float 0.609, golden vs ECSQ-float 0.663 |

The residual stream of SmolLM2 has massive activations (calibrated max |x| = 19,813 against typical values near 1).
With the default 16-bit RES the compiler picks `res_frac = 0` and the integer golden model collapses (perplexity
346,074 on the same data, float+ECSQ unaffected at 10.54).  Widening RES and T to 24 bits (`res_bits`/`t_bits`, which
required making the wo / w2 output width follow `t_bits`) gives `res_frac = 8` and the 14.4 above.  The remaining 1.37x
over float+ECSQ is much larger than for the stories models and was not investigated (candidate causes: int8 activation
quantisation with those outliers, int8 KV, 8-bit probabilities, the small calibration set).  So a SmolLM2-class core needs
24-bit RES/T RAMs at least; the area cost of that was not measured.  **Section 10 diagnoses and closes this gap (1.014x).**

### 9.6 Limitations of the generalised core

- Supported: Llama-style blocks (RMSNorm, GQA with n_heads % n_kv_heads == 0, even head_dim, SwiGLU, no biases, RoPE with
  one theta).  Not supported: attention / MLP biases, QK-norm, RoPE scaling (Llama-3.1 / YaRN), sliding windows, MoE.
- Lanes: power of two, no larger than `rot`; `rot` a power of two >= 4.  res_bits / t_bits are parameters; RTL simulation
  covers 16/20 (stories models, random configs) and 24/24 (random config `wide24`).
- 15M-weight ROM images (embedding: 9.2 M words) are emitted from Python lists and take about 45 s; the per-row matvec
  overhead (2 cycles per row) is about 10% of the head's time at L=16 and grows with L.
- Attention is still one MAC per cycle (one K/V read port) and dominates cycles at long context; NMUL=2 only speeds RoPE.
- The matvec requant (56-bit product shifter per row) is untouched and is now 50-67% of the logic.
- stories15M quality at alpha = 0.55: perplexity is 1.05x float+ECSQ (260K: 1.03x), but top-1 agreement golden vs ECSQ-float is
  0.896 (0.948 for 260K); no alpha sweep was run for 15M.  The 15M RTL test covered 32 steps, not 64.

## 10. Closing the integer-vs-float gap: error attribution and per-token dynamic scales

Section 9.5 left SmolLM2-135M at 1.37x float+ECSQ with the cause unknown.  This section adds an error-attribution
harness, finds the cause (static scales sized for one massive-activation token), and fixes it with three cheap
hardware changes, kept bit-exact between golden and RTL.  All runs are CPU only.

### 10.1 Harness

- **`batch.BatchCore`** runs the microcode program for a whole teacher-forced sequence at once (positions batched,
  BLAS matmuls, causal masks).  With every mechanism exact it is **bit-identical** to stepping `GoldenCore`
  (tested on random configs, including 24-bit and outlier cases).  It is 15-25x faster: golden perplexity of
  stories15M on 7,336 tokens takes 33 s instead of about 800 s; SmolLM2 on 4,199 tokens takes 83-150 s.  The QUANT
  shift calibration and `flow.evaluate_quality` now use it, and Hessian collection uses a batched float forward
  (`FloatModel.forward_seq`).  stories15M compiles in 84 s instead of 453 s.  The old numbers are reproduced
  (260K: 4.918 / 4.773 / 3.536; 15M: 3.637 vs 3.640, float+ECSQ 3.459, float 2.9925).
- **Mechanisms.**  Every integer approximation is a named switch that can be made *ideal*: the exact real arithmetic,
  kept in the same integer units so exact and ideal ops compose.  With all switches ideal the core computes
  float + ECSQ (checked to 4e-14 with float64 codes, 2e-5 with the float32 copy used now).  The switches are:

  | key | approximation | key | approximation |
  |---|---|---|---|
  | resr / ress | residual rounding / saturation | score | score scale to Q8 log2 units |
  | rsqrt | RMSNorm 1/sqrt (LUT + Newton, integer mean) | exp | exp2 LUT + shift |
  | normq | RMSNorm Q7 output rounding | recip | softmax reciprocal |
  | tsat | T saturation | p8 | probability rounding |
  | a8r / a8c | int8 matvec-input rounding / clipping (per site kind: attn, o, ffn, down, head) | pvout | p.V output rounding |
  | qk16 | q, k matvec outputs | h13 | w1 / w3 outputs |
  | rope | Q14 cos/sin tables | silu | SiLU LUT |
  | qk8 | int8 q, k after RoPE | gate | gate product rounding |
  | v8 | int8 v | logit | logits |

  Two views are reported: **only** (a single mechanism integer, everything else ideal: its cost alone) and **loo**
  (everything integer except one mechanism: the gain from fixing it).  Any key can also be restricted to one layer.
- `research/transformer/attrib.py` runs the experiments and rebuilds variant programs from a cached ECSQ model in
  seconds.  `outliers.py` gives the activation statistics, `attr_table.py` prints the tables, `area.py` runs the
  synthesis comparisons and `rtl_smol.py` runs the big-model RTL simulation.
- **Evaluation sets.**
  - SmolLM2: 24 held-out TinyStories stories, **4,199 tokens** (section 9.5 used 1,113).  64 calibration stories
    (12,019 tokens) for the Hessians and GPTQ; 12 for the shift calibration.
  - stories15M: 40 stories, 7,336 tokens.
  - stories260K: 40 stories, 7,960 tokens.

### 10.2 Diagnosis

**Outlier structure (SmolLM2, float model, 8 sequences):**

- The massive activations belong to **one token, position 0 (BOS, `<|endoftext|>`)**, the attention sink.
- **Layer 11's down-projection** writes |x| = 19,813 into **residual channel 507**.  The gate channels doing this
  are 1229 and 1487, at 2,308 and 1,014, against a median per-token gate max of 1.4: a 1,600x ratio.  The
  value stays in the stream for layers 11-27.
- Layer 28's down-projection (gate channel 678 at 2,592) removes it again.
- Smaller BOS-only spikes appear in the layer 2, 9 and 10 gates (ratio 20-76x).
- Every other token has max |residual| of 70-560.  The normalised inputs (attn / ffn / head) have max/median
  ratios of only 1.2-2.1, and K, V and q only 1.2-2.4.

**The core's static scales** are calibrated on the maximum over all tokens, so they are set by BOS:

- The **gate** has a static shift that puts its maximum at 4,096 T units.  A typical token's gate then gets about
  1-3 integer levels in layer 11.
- The **down-site QUANT shift** is likewise set by BOS.

Attribution of the old arithmetic (24-bit RES / T for SmolLM2; % of perplexity over float+ECSQ for "only", % of
the golden excess removed for "loo"):

| mechanism | SmolLM2 only | SmolLM2 loo | 15M only | 15M loo | 260K only | 260K loo |
|---|---:|---:|---:|---:|---:|---:|
| **a8r (int8 input rounding)** | **+35.4%** | **82%** | **+4.75%** | **90%** | +0.87% | 34% |
| - of which down site | +31.3% | 71% | +3.64% | 77% | +0.53% | 9% |
| - ffn / head / o / attn sites | +0.85 / +0.38 / +0.19 / -0.12% | | +0.11 / +0.12 / +0.15 / +0.10% | | +0.23 / +0.02 / -0.01 / +0.07% | |
| **gate rounding (static shift)** | **+6.59%** | 1% | +0.08% | 4% | -0.02% | 10% |
| p8 (8-bit probabilities) | +0.91% | -1% | +0.25% | -2% | +0.03% | 9% |
| qk8 (int8 q / k) | +0.50% | -3% | +0.16% | 18% | **+1.65%** | **56%** |
| normq | +0.16% | -16% | +0.01% | -3% | +0.02% | 3% |
| resr | +0.07% | -5% | +0.06% | 18% | +0.00% | 3% |
| h13 | +0.10% | -5% | +0.03% | -5% | +0.04% | 9% |
| silu (LUT) | -0.13% | -1% | +0.12% | 8% | -0.37% | 3% |
| v8, rsqrt, rope, score, exp, recip, pvout, ress, tsat, a8c, logit, qk16 | each within +-0.05% | | each within +-0.05% | | each within +-0.05% | |
| **golden / float+ECSQ** | **1.356x** | | **1.051x** | | **1.030x** | |

Reading the table:

- The "loo" values are not additive.  Removing one small error source changes which rounding pattern the rest
  produce, which moves perplexity by about +-1% (several loo entries are negative).  "Only" is the cleaner measure.
- **Clipping costs nothing** (a8c, ress, tsat are about 0).  The loss is resolution for typical tokens, because
  the static scales are sized for BOS.
- 24-bit RES itself is fine (resr +0.07%).

### 10.3 Fixes (all hardware-plausible, golden and RTL in lockstep)

1. **Per-token dynamic QUANT shift** (`dyn` bit per QUANT op):
   - A first pass computes max |T| over the vector (abs + compare into the MAC accumulator).  The shift is
     `max(sh, bitlen(max) - 7)`, so the largest element lands in [64, 127].  The bit length comes from the
     existing priority encoder.
   - The shift of the last QUANT is kept in a 6-bit register **XSH**.  The matvec row requant now shifts by
     **SH - she - XSH**; SH is compiled for input shift 0, so static programs give bit-identical results.
   - Cost: n + 1 cycles per dynamic QUANT.
2. **Per-token dynamic SILU gate shift** (`dyn`, `gt` fields):
   - A first pass computes max |silu x h3|.  The shift is `max(shg, bitlen(max) - gt)`, so |gate| < 2^gt.
   - The SILU shift (static or dynamic) goes to register **ESH**.  The next QUANT adds it to XSH and clears it, so
     the down matvec undoes both exponents.  The gate vector is effectively block floating point with one exponent
     per token.
   - Cost: hidden + 1 cycles per layer.
3. **Wide h3** (`wide_h3`): w3's output is t_bits wide at 2^(t_bits-3) per calibrated max, instead of int16 at 2^13.
   The gate target becomes `gt = t_bits - 2 - log2(rot)` (FWHT headroom; 16 at t_bits 24), instead of 12.  No
   cycles; the multiplier was already wide enough.
4. **Probability width** `pbits` (default 8, adopted 12).  p = min(P, round(p_exp * P / sum)) with P = 2^pbits - 1.
   The p.V output shift grows by pbits - 8, and the wo requant constant absorbs the remaining ratio
   (2^pb - 1) / (255 x 2^(pb-8)).  The scale folded into wo's columns is unchanged, so the ECSQ weights are reused.
5. **Compiler: `res_frac` is limited by min(res_bits, t_bits)**, because the wo / w2 outputs (residual updates)
   pass through T at the residual scale.  Without this cap, RES 24 / T 20 collapsed on SmolLM2 (ppl 74,252): BOS's
   19,813 update saturated in T.

CLI / flow: `--dyn attn,o,ffn,down,head --gdyn --wide-h3 --pbits 12` (`hw=` dict in `compile_model`).

Candidates that the evidence did not support:

- **SmoothQuant-style per-channel scales.** Folding a ~1,000x column scale into the rotated, row-normalised ECSQ
  weights would inflate w2's row std and destroy its quantisation.
- **An outlier side path.** The per-token exponent already removes the BOS outlier's effect on typical tokens.
- **Block-floating-point residual.** RES is only dim words, so plain 24-bit fixed point is cheap, and the attribution
  shows residual rounding at +0.07%.
- **Rotation before the residual requant** and **LUT changes** (all LUT mechanisms are below 0.05%).

### 10.4 Results

SmolLM2-135M variants (24-bit RES / T unless noted), 4,199 tokens: float 7.469, float+ECSQ 8.547:

| arithmetic | golden ppl | golden / float+ECSQ |
|---|---:|---:|
| static scales (before) | 11.593 | 1.356x |
| dynamic QUANT at the down site only | 9.615 | 1.125x |
| + dynamic gate shift | 8.981 | 1.051x |
| dynamic QUANT at all sites + dynamic gate | 8.862 | 1.037x |
| + wide h3 | 8.785 | 1.028x |
| **+ 12-bit probabilities (adopted)** | **8.666** | **1.014x** |
| adopted, RES 20 / T 24 | 8.853 | 1.036x |
| adopted, RES 20 / T 20 | 8.943 | 1.046x |
| dynamic all + gate, RES 20 / T 20 | 8.829 | 1.033x |
| dynamic all + gate, RES 16 / T 20 (res_frac = 0) | 27,600 | collapse |

Before / after for all three models (adopted arithmetic; stories models at their default 16-bit RES / 20-bit T):

| model (eval tokens) | float | float+ECSQ | golden before | golden after | after / float+ECSQ |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M, RES/T 24 (4,199) | 7.469 | 8.547 | 11.593 (1.356x) | **8.666** | **1.014x** |
| stories15M (7,336) | 2.992 | 3.459 | 3.637 (1.051x) | **3.469** | **1.003x** |
| stories260K (7,960) | 3.536 | 4.773 | 4.918 (1.030x) | **4.877** | **1.022x** |

Other variants:

- **stories15M:** dynamic all + gate 3.474; + wide h3 3.481; dynamic down + gate 3.491.
- **stories260K:** dynamic all + gate 4.873; pbits 12 alone 4.929.
- **Top-1 agreement.**  260K golden vs ECSQ-float went from 0.948 to 0.950.

**Remaining attribution with the adopted arithmetic** ("only", % over float+ECSQ):

| mechanism | SmolLM2 | stories15M | stories260K |
|---|---:|---:|---:|
| a8r (int8 input rounding, now per-token scaled) | +0.91% | +0.20% | +0.20% |
| qk8 (int8 q / k, static scale) | +0.37% | +0.16% | **+1.65%** |
| normq (Q7 norm output) | +0.27% | +0.01% | +0.02% |
| h13 | +0.10% | +0.02% | +0.03% |
| resr | +0.07% | +0.05% | +0.00% |
| silu | -0.15% | +0.12% | -0.37% |
| p8 / gate / everything else | <= 0.03% each | <= 0.04% each | <= 0.04% each |

### 10.5 Cost

Logic, Yosys generic gates, same cell table (ROM/RAM blackboxed).  "Before" is the pre-change source re-synthesised
with the same flow:

| design | before | dynamic + wide h3, pbits 8 | adopted (pbits 12) | delta |
|---|---:|---:|---:|---:|
| stories260K, L=4, NMUL=1: total | 141,906 | 153,828 | **156,912** | +15,006 (+10.6%) |
| - vector unit | 72,572 | 81,362 | 83,864 | +11,292 |
| - matvec engine (8-bit requant shift - XSH) | 71,406 | 72,162 | 72,162 | +756 |
| - flops | 554 | 572 | 572 | +18 (XSH, ESH, QUANT shift) |
| stories15M, L=16: total | 235,472 | - | **247,344** | +11,872 (+5.0%) |
| - vector unit | 77,292 | - | 88,592 | +11,300 |

**Logic.**

- The vector unit grows by about 11.3k transistors at either size.  That covers the abs / compare max-reduction
  feeding the accumulator, the two shift computations, the wider probability path, and the larger accumulator for
  the gate products: ACCW >= t_bits + 18 bits, unchanged at 260K / 15M widths.
- The relative cost falls with model size: +10.6% at 260K and +5.0% at 15M.  At SmolLM2 or 8B scale it is
  negligible next to the lane array.

**Storage.**

- 12-bit probabilities need no extra RAM: they live in T, which is already 20+ bits wide.
- SmolLM2 needs RES / T at 24 bits instead of 16 / 20.  That adds 576 x 8 = 4.6 kbit of RES and about
  7.3k x 4 = 29 kbit of T.  The KV cache is 23.6 Mbit at ctx 256, so this is under 0.2% of the RAM.

**Cycles.**

- One extra pass per dynamic QUANT (n + 1) and per SILU (hidden + 1).
- stories260K: 118,590 to 121,460 cycles / token (+2.4%, 64-step average).
- stories15M: about 1.286 M to 1.301 M (+1.2%, 16 steps).
- SmolLM2 at L=64: 3.69-3.80 M cycles / token, of which about 145 k (3.9%) is the extra passes.
- The max could instead be tracked during the preceding FWHT's last stage / the matvec writes, which would remove
  most of these cycles; this was not done.

### 10.6 Verification

- **stories260K, adopted arithmetic, L=4:** RTL vs golden over **64 consecutive decode steps**.  token_out,
  all 512 logits and all KV rows match 64/64, and a 60-op RES / T / XQ trace at step 9 matches.
- **stories15M, adopted arithmetic, L=16:** **16/16 steps** bit-exact (32,000 logits each, KV rows, 60-op trace).
- **SmolLM2-135M, adopted arithmetic (RES / T 24, pbits 12), L=64:** **4/4 decode steps** (BOS + "Once upon a")
  bit-exact on token_out, all 49,152 logits and all KV rows of the 30 layers.
  - Wall clock: RTL / ROM image generation 59 s (now vectorised; the old per-symbol Python encoding would not fit
    in memory), CXXRTL export + g++ -O1 192 s, simulation 166 s for 4 steps (about 41 s / token, about 90 k
    cycles/s).
  - Longer runs are only a matter of time, at about 41 s per token.
- **Tests:**
  - `tests/test_transformer_batch.py`: BatchCore vs stepped golden, bit-exact.  All-ideal = float+ECSQ.  Covers
    16/20 and 24/24 bits, injected BOS-like massive activations, dynamic QUANT at all sites or only down, dynamic
    gate, wide h3, pbits 10 / 12.  Also unit tests of the dynamic QUANT and SILU shift definitions.
  - `tests/test_transformer_param.py`: two new random configs simulated in CXXRTL against golden.  `dyn_outlier24`
    is 24/24 bits with all dynamic options, pbits 12 and injected outliers.  `dyn_hd20` is 16/20 bits with all
    dynamic options, NMUL=2, L=8 and rotation block 8.  The old cases now also start with the outlier token.

### 10.7 Limitations and open problems

- **SmolLM2 needs 24-bit RES and T** even with dynamic scales: 20/20 gives 1.046x and 16-bit RES collapses.
  - The BOS massive activation (19,813) has to live in the residual next to values of order 0.01-1.
  - A per-token exponent on RES (block floating point with the alignment shift in ADD) would allow 16 bits.  It was
    not needed for the target, since 24-bit RES is a few kbit.
- **Remaining SmolLM2 gap (1.4%):**
  - Per-token int8 resolution (a8r +0.9%).
  - Static int8 q/k (+0.4%).
  - The Q7 norm output (+0.3%).
- **stories260K is limited by int8 q/k** (+1.65%; head_dim 8).  A per-head dynamic q shift (the score scale
  absorbs it) is the obvious next step; not done.
- **Each perplexity is one calibration and rotation seed.**  Moving the rounding pattern alone changes perplexity by
  about +-1% (the negative loo entries), so ratios within about 1% of each other are not significant.
- **The SmolLM2 eval is still TinyStories, out of domain for SmolLM2, and 4,199 tokens.**  No wikitext or zero-shot
  evaluation was run.
- **The dynamic passes cost cycles** (2-4%) that max tracking in the producing op would remove.
- **The SmolLM2 RTL run covered 4 steps, not 64**, at about 41 s per step on CPU.
