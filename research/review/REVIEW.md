# Independent review, 2026-11-26

An adversarial review of the quant, hardware model, transformer and circuit claims, done before writing the preprint.
Everything was re-checked on CPU; no quantization was re-run (the GPU was unavailable). `interp.py` re-derives the
"bits to match" numbers from the results JSON files.

The two most important findings were re-checked independently after the review:
- **C2.** With `--embed-bpw 8`, the 8B N6 central binary estimate goes from 433 to 536 mm² and from $261 to $310.
- **C3.** The Taalas configuration (3.6 b, 17k tok/s, 4K fp16 KV in SRAM) gives 769 mm² under `central` but 497 mm²
  under `sky130_1l` / `sky130_2l`.

## Verdict
The engineering is real and mostly reproducible:
- the full suite passes (54/54);
- the transformer RTL is bit-exact when re-run;
- the bits-per-weight bookkeeping is correct;
- the SKY130 cells are DRC-clean.

The headline claims rest on three weak points:
1. **Weak baselines.** NVFP4/MXFP4 use plain rounding (RTN). The 3/6 mix has no Hadamard rotation.
2. **Inconsistent embedding accounting.** The estimator stores the embedding/LM head at 2.78 bpw; the quality study
   kept them at 8 bits.
3. **The 175 mm² lower bound contradicts the Taalas anchor** (C3).

Against the fairest fixed-rate baseline (INT3 g64 + Hadamard + GPTQ), entropy coding saves about 0.4 bpw (about
12%), not 27–30%.

## Verified

| Claim | Result |
|---|---|
| Test suite | 54 passed |
| bpw bookkeeping (`ecsq.code_stats`, `run.py _q_tensor`) | Correct. The real Huffman payload, 8 b/row step, 32 b/tensor scale and code tables are all counted. Embedding is 8-bit for every method except BF16. |
| Bits to match (`interp.py`) | Exact. 3/6 mix → 2.783 / 2.722 / 2.741. NVFP4 → 3.185 / 3.164 / 3.169. 1.5B C4 → 2.700 / 3.208. 0.5B C4 NVFP4 → 3.367. |
| Calibration/eval leakage | None. Train vs test/validation splits throughout. 0.5B/360M are calibrated in-domain (WikiText train → WikiText test), which favours the GPTQ methods. |
| Transformer bit-exactness | 64/64 tokens, logits and KV rows. ppl float 3.536 / float+ECSQ 4.773 / golden 4.918. Yosys failed in the reviewer's environment (not debugged). |
| 8B N6 estimator arithmetic | 22.32 Gbit × 0.0171 µm²/bit = 382 mm² ROM, 433 mm² total. Yield 0.659, 131 DPW, $260.9. Matches by hand. |
| Taalas check | Central gives 769 mm², reproduced. |
| Huffman decoder | 4,130 transistors at lmax 12 (2,210 at lmax 8, 4,950 at lmax 16). |
| Lanes < 1 mm² at 150 tok/s | About 0.28 mm². Robust even to 10x error. |
| DRC | 0 violations on 16 cells in Magic and KLayout. |
| One-hot b=2 gain | 1.35x for the cell alone, 1.30x with periphery. Ankhdjet ratios of 3.14x / 3.73x are as stated. |

## Problems

### Critical

**C1. The baselines are weaker than ECSQ in two ways.**
- **The 3/6 mix never gets a rotation.** It runs without Hadamard (`run.py` SUITES "fixed"; `big.py:510`). INT3 g64 +
  Had + GPTQ at 3.30 bpw beats it on all three models (ppl, INT3 vs 3/6 mix):

  | Model | INT3 g64 + Had + GPTQ (3.30 bpw) | 3/6 mix (3.76 bpw) |
  |---|---:|---:|
  | Qwen 0.5B | 15.11 | 15.45 |
  | SmolLM2-360M | 13.71 | 14.36 |
  | Qwen 1.5B | 10.25 | 10.50 |
- **The fair saving is about 12%.** ECSQ needs 2.89–2.91 bpw to match INT3 g64 + Had + GPTQ.
- **NVFP4/MXFP4 use RTN.** INT4 per-row + Had + GPTQ (4.02 bpw) beats NVFP4 RTN (4.5 bpw).

Fix:
- Add 3/6 mix + Had + GPTQ.
- Add NVFP4/MXFP4 with rotation + GPTQ (MR-GPTQ).
- Make the headline "≈ −0.4 bpw (≈12%) vs the best fixed-rate rotated GPTQ format".

**C2. The embedding/LM head are counted differently in the two halves of the project.**
- `stream_rom.py` defaults `embed_bpw` to `bpw`.
- 8B, central, binary: 433 → 536 mm², $261 → $310.
- sky130_2l, one-hot b=2: 175 → 214 mm².
- All-in for 8B is about 3.46 bpw, not 2.78.

Fix: use `--embed-bpw 8`, or quantize the LM head with ECSQ and measure the quality.

**C3. The 175 mm² lower bound contradicts the Taalas anchor.**
- `sky130_*` predicts HC1 at 497 mm² against the real 815.
- The b=2 one-hot cell behind 175 mm² has its own problems:
  - it needs undrawn met3 straps;
  - unstrapped, it misreads at R=512 with a 4 ns cycle;
  - li1 has no N6 equivalent;
  - Ankhdjet's ASAP7 estimate is 2.5x worse than grid-unit scaling predicts.

Fix: make `central` the primary number and treat `sky130_*` only as an optimistic sensitivity. Never quote 175 mm²
in the pitch.

### Major

- **M1. The Taalas check is not independent.**
  - The central corner was committed together with the check.
  - The free unknowns (context, KV precision) span 613–998 mm².
  - N6 logic density is derived from HC1.
  - ROM periphery is a flat 1.25x regardless of throughput. That implies 17k tok/s costs only 15–70 mm² more than
    150 tok/s, which is implausible: read bandwidth is about 490 Tbit/s.

  Fix: say "consistent with", not "validated". Add periphery that grows with throughput, and a power model.
- **M2. Quality was never measured with the hardware's arithmetic at scale.** The study uses bf16 activations; the
  hardware uses int8 activations with static power-of-two shifts and an int8 KV cache. On stories260K, golden vs
  float is 1.39x.

  Fix: weight-ECSQ + static A8 + KV8 at ≥1.5B.
- **M3. The 8B claim is an extrapolation.** Llama-3.1-8B quantizes worse than Llama-2.
- **M4. The evaluation is thin.** Perplexity only, one seed, in-domain calibration at 0.5B.

  Fix: 3 seeds, lm-eval zero-shot tasks.
- **M5. The cost counts mask NRE only.** "$170" is $51 of silicon + package plus $120 of masks. Design and
  verification NRE, PHY IP, test, re-spins and per-model masks are missing. At 10k units the central chip is $1,341.

  Fix: show cost with and without NRE, a volume sweep, and an engineering-NRE line.
- **M6. The hw report compares at unequal quality.** It uses 2.5 bpw, which is below Taalas-style quality. At
  matched quality: INT3 + Had at 3.30 bpw gives 511 mm², ECSQ at 2.89 bpw gives 450 mm² (−12%).

  Fix: regenerate at matched-quality bpw.
- **M7. Decoder and bookkeeping assumptions don't match.**
  - Bookkeeping uses per-tensor Huffman tables, but the measured decoder has a constant table. Shared lanes need
    loadable tables or one shared code.
  - No error resilience: one ROM defect desynchronises a stream until the next row start.
  - No ROM redundancy in the yield model.
- **M8. The transformer report overstates what it proves.**
  - "1.03x" hides 1.39x vs float.
  - 3.018 b/w excludes row steps (3.128 with them).
  - 12% zero padding on w2 is ignored.
  - At 118k cycles/token it is not the 8B streaming architecture.
  - The unit test checks only 3 steps.

### Minor
- SPICE functional check at R=512 reads 12 sampled rows, not every row.
- No real LVS: connectivity comes from Magic extraction plus a script. Magic DRC logs are not saved in `out/`.
- The SKY130 grid unit uses standard-cell track pitches (0.46 × 0.34 µm). Minimum met1 pitch (0.28 µm) gives 3.75 GU
  instead of 3.09 for the binary cell (+21%).
- ROM periphery is 1.25x while SRAM overhead is 1.6x. A real ROM macro is likely 1.3–1.6x.
- Ankhdjet comparison: a storage-only minimum cell vs an as-built analog compute-in-memory cell. Say so.
- The quoted "175–446 mm²" mixes configurations. For 8B at N6 it is 175–433 mm².
- 8K context with int8 KV needs 81 GB/s, more than one x64 LPDDR5X.

## Wording to change
- "27–30% fewer bits than Taalas" → "vs our unrotated GPTQ 3/6 proxy. About 12% vs the best fixed-rate rotated
  GPTQ format."
- "Fewer bits than NVFP4" → "than NVFP4 with RTN".
- "8B at 2.78 bpw" → "block linears 2.78 bpw; about 3.46 bpw all-in with an 8-bit embedding/LM head".
- Drop 175 mm² / $170, or label it as an optimistic corner. Show cost without NRE.
- "Predicts Taalas within 6%" → "the central corner is consistent with HC1 under assumed 4K fp16 KV; other
  assumptions give 613–998 mm²".
- Every area comparison with HC1 must state 150 vs 17,000 tok/s, KV location, context length, untimed lanes and no
  power model.
- Transformer: "stories260K, 64 steps, one prompt; 1.39x ppl vs float".
- One-hot: "≤1.35x in SKY130 with two line layers incl. an undrawn strap; 1.04x with one layer; unverified at FinFET".

## Novelty
**Prior art:**
- ECSQ with Hessian-weighted distortion: Choi, El-Khamy & Lee, ICLR 2017.
- Deep Compression; DeepCABAC / MPEG NNR.
- Rotation + GPTQ: QuaRot, SpinQuant, QuIP#, QTIP, HIGGS, MR-GPTQ.
- Hardware Huffman decoders for LLM weights: Huff-LLM, EntroLLM, Ecco (ISCA 2025).
- ROM LLM hardware: BitROM, Ankhdjet, TOM (arXiv 2602.20662), Taalas HC1.
- Multi-bit mask ROM: e.g. US 5,406,511.

**Strongest defensible contribution:**
1. An open, end-to-end, bit-exact flow from a Llama checkpoint to RTL with entropy-coded weight streams in mask ROM.
2. A hardwired chip's fixed read order removes the random-access cost of variable-length codes: ≈ −0.4 bpw vs the
   best fixed-rate rotated GPTQ format, with a measured decoder cost.
3. An open SKY130 limiting result: one-hot via cells give ≤1.35x per bit.

**Needed for each venue:**
- **(a) Preprint.** Fix C1–C3 and M6. Add baselines: 3/6 + Had, MR-GPTQ NVFP4/MXFP4, QTIP/QuIP# at matched bpw.
  Use honest wording. Run 3 seeds.
- **(b) Workshop.** Everything in (a), plus:
  - Llama-3.x (1B/3B, ideally 8B);
  - W-ECSQ + A8 + KV8 quality;
  - downstream tasks;
  - a consistent embedding/LM-head treatment;
  - a comparison with QTIP's bitshift trellis, including decoder area.
- **(c) Top venue.** Everything in (b), plus:
  - full 8B results at multiple seeds;
  - P&R and timing of the lane and decoder;
  - a ROM macro with periphery and power at FinFET, or a tape-out;
  - an ECC/error-resilience analysis;
  - throughput-dependent periphery;
  - energy per token vs GPU, Taalas and BitROM.

## Not verified
- No quantization was re-run (GPU unavailable).
- Lane synthesis was not re-run, and the reviewer's transformer Yosys run failed.
- SPICE was not re-run.
- Taalas facts come from press only.
- No public FinFET mask-ROM bitcell exists to check the grid-unit transfer against.

## Sources
- Taalas HC1: cnx-software (2026-02-22), heise, Kaitchup.
- Choi et al. arXiv 1612.01543.
- BitROM 2509.08542; Ankhdjet 2608.26206; TOM 2602.20662.
- Huff-LLM 2502.00922; EntroLLM 2505.02380; Ecco 2505.06901.
- MR-GPTQ 2509.23202.
- US 5,406,511.
