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

- **Verified model:** only stories260K. dim 64, head_dim 8, rotation blocks of 64 and a power-of-two lane count are
  hard-wired assumptions.
- **Timing:** no timing, place and route or power. Transistor counts come from a generic gate mapping.
- **Memory model:** memories have asynchronous reads; in simulation, arrays are padded to a power of two.
- **Simulation:** 2-state CXXRTL.
- **Performance:** throughput is not optimised (118k cycles per token).
- **Quality:** quality at alpha=0.55 is visibly degraded; GPTQ was calibrated non-sequentially; the first-order
  fixed-point choices were not individually ablated.
- **Quantization:** a shared Huffman table costs 0.009 b/w versus per-tensor tables.
- **Memory sizing:** the KV depth (ctx 256 default, not 512) and the debug-only logits RAM are sim conveniences.
