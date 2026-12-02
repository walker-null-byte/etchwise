"""End-to-end flow: compile -> quality (float / ECSQ / integer golden) -> RTL -> CXXRTL bit-exact sim -> synthesis."""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

from . import quality, rtl, sim, synth
from .compiler import compile_model, Compiled, default_paths
from .model import load_tokenizer
from .golden import GoldenCore
from .model import FloatModel, decode_tokens
from .quantize import bit_budget

PROMPTS = ["Once upon a time", "One day, a little girl named Lily", "Tom and his dog went to the park.",
           "The sun was shining and the birds", "Mia wanted to build a big", "There was a big, scary monster"]


def golden_generate(core: GoldenCore, prompt, n_new):
    core.reset_cache()
    return quality.greedy(lambda t, p: core.step(t, p)["logits"] / 4096.0, prompt, n_new, ctx=core.ctx)


def evaluate_quality(c: Compiled, log=print, n_held=40, gen_len=200, n_prompts=len(PROMPTS)):
    cfg = c.cfg
    sp = c.data["sp"]
    held = c.data["held"][:n_held]
    fm = FloatModel(cfg, c.w)
    fq = FloatModel(cfg, c.qm.float_weights())
    core = GoldenCore(c.prog, c.qm)
    q = {}
    t0 = time.time()
    q["n_eval_tokens"] = int(sum(len(s) - 1 for s in held))
    q["ppl_float"] = quality.perplexity(quality.float_logits_fn(fm), held)
    q["ppl_float_ecsq"] = quality.perplexity(quality.float_logits_fn(fq), held)
    q["ppl_golden"] = quality.perplexity(quality.golden_logits_fn(core), held)
    q["golden_vs_ecsq_ppl_ratio"] = q["ppl_golden"] / q["ppl_float_ecsq"]
    log(f"  perplexity ({q['n_eval_tokens']} held-out tokens): float {q['ppl_float']:.3f}  float+ECSQ "
        f"{q['ppl_float_ecsq']:.3f}  integer golden {q['ppl_golden']:.3f}  (golden/ECSQ = {q['golden_vs_ecsq_ppl_ratio']:.3f})")
    # float-generated text (greedy, 200 tokens) from several prompts; teacher-forced top-1 agreement
    seqs, texts = [], []
    for pr in PROMPTS[:n_prompts]:
        prompt = [sp.bos_id()] + sp.encode(pr)
        c0 = fm.new_cache()
        gen = quality.greedy(lambda t, p: fm.step(t, p, c0), prompt, gen_len, ctx=c.prog.params["ctx"])
        seqs.append(prompt + gen)
        texts.append(decode_tokens(sp, prompt + gen))
    ff, fe, gf = quality.float_logits_fn(fm), quality.float_logits_fn(fq), quality.golden_logits_fn(core)
    q["top1_ecsq_vs_float"], n1 = quality.top1_agreement_seq(ff, fe, seqs)
    q["top1_golden_vs_float"], _ = quality.top1_agreement_seq(ff, gf, seqs)
    q["top1_golden_vs_ecsq"], _ = quality.top1_agreement_seq(fe, gf, seqs)
    q["top1_tokens"] = n1
    log(f"  top-1 agreement on {len(seqs)} float-generated {gen_len}-token continuations ({n1} tokens): "
        f"ECSQ-float vs float {q['top1_ecsq_vs_float']:.3f}, golden vs float {q['top1_golden_vs_float']:.3f}, "
        f"golden vs ECSQ-float {q['top1_golden_vs_ecsq']:.3f}")
    gg = golden_generate(core, [sp.bos_id()] + sp.encode(PROMPTS[0]), min(80, gen_len))
    q["sample_golden"] = decode_tokens(sp, [sp.bos_id()] + sp.encode(PROMPTS[0]) + gg)
    q["sample_float"] = texts[0][:400]
    q["eval_seconds"] = time.time() - t0
    log(f"  golden sample: {q['sample_golden'][:240]!r}")
    return q


def run_rtl_sim(c: Compiled, build_dir, meta, n_steps=64, log=print, opt="-O1", trace_ops=60):
    """Greedy generation of n_steps tokens: golden produces the token chain, the RTL must reproduce every step."""
    sp = c.data["sp"]
    core = GoldenCore(c.prog, c.qm)
    prompt = [sp.bos_id()] + sp.encode("Once upon a time")
    gen = golden_generate(core, prompt, n_steps)
    toks = (prompt + gen)[:n_steps]
    meta = dict(meta, n_layers=c.cfg.n_layers, vocab=c.cfg.vocab_size)
    t0 = time.time()
    sim.build(build_dir, meta, opt=opt, log=log)
    t_build = time.time() - t0
    core = GoldenCore(c.prog, c.qm)
    ts = min(len(prompt) + 4, n_steps - 1)
    r = sim.verify(core, build_dir, toks, trace_ops=trace_ops, trace_step=ts)
    r["build_seconds"] = t_build
    r["n_prompt"] = len(prompt)
    r["trace_step"] = ts
    r["text"] = decode_tokens(sp, toks)
    # RTL's own greedy chain: token_out of step i must equal the next fed token for generated positions
    log(f"  RTL vs golden over {r['steps']} consecutive decode steps (prompt {len(prompt)} + greedy): "
        f"token_out {r['tok_match']}/{r['steps']}, logits {r['logit_match']}/{r['steps']} ({c.cfg.vocab_size} int values each), "
        f"KV rows {r['kv_match']}/{r['steps']}; layer-0.. trace of {r['trace_ops']} ops at step {ts}: "
        f"{'all match' if r['trace_ok'] else 'MISMATCH'}; avg {np.mean(r['cycles']):.0f} cycles/token; "
        f"bit-exact={r['bit_exact']}")
    return r


def run_flow(model, out, lanes=4, alpha=0.55, ctx=256, steps=64, do_sim=True, do_synth=True, n_held=40, log=print,
             rot=64, nmul=1, tok=None, data=None, do_quality=True, n_cal=150, n_shift_cal=12, trace_ops=60, opt="-O1", reuse=False, res_bits=16, t_bits=20, hw=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(model=str(model), lanes=lanes, alpha=alpha, ctx=ctx, rot=rot, nmul=nmul, hw=hw)
    log(f"[1/5] compile: calibrate, ECSQ (alpha={alpha}) with GPTQ, scales, program")
    t0 = time.time()
    pk = out / "compiled.pkl"
    if reuse and pk.exists():
        prog = pickle.loads(pk.read_bytes())
        c = Compiled(prog.cfg, None, prog.qm, prog, prog.scales, {}, dict(sp=load_tokenizer(tok or default_paths(model)[0])),
                     prog.lay)
        log(f"  reused {pk}")
    else:
        c = compile_model(model, alpha=alpha, ctx=ctx, cache=out / "calib.pkl", verbose=False, rot=rot, tok=tok,
                          data=data, res_bits=res_bits, t_bits=t_bits, n_cal=n_cal, n_shift_cal=n_shift_cal, n_held=n_held,
                          hw=hw)
        pk.write_bytes(pickle.dumps(c.prog))
    bb = bit_budget(c.qm)["_total"]
    code = c.qm.code
    summary["compile_seconds"] = time.time() - t0
    summary["bits"] = dict(bpw_global_code=bb["bpw_global"], bpw_per_tensor_code=bb["bpw_tensor"], entropy=bb["entropy"],
                           bpw_with_scales=bb["bpw_global_with_scales"], n_weights=bb["n"],
                           code_lmax=code.lmax, n_symbols=len(code.symbols), payload_bits=bb["payload_bits"],
                           scale_bits=bb["scale_bits"], emb_bits=int(c.qm.emb_q.size * 8 + 16 * c.cfg.vocab_size))
    log(f"  {bb['n']:,} block+head weights; Huffman (one shared code, {len(code.symbols)} symbols, lmax {code.lmax}): "
        f"{bb['bpw_global']:.3f} b/w (per-tensor codes {bb['bpw_tensor']:.3f}, entropy {bb['entropy']:.3f}); "
        f"{bb['bpw_global_with_scales']:.3f} b/w with 8-bit row steps; program {len(c.prog.instrs)} ops; "
        f"qsh {sorted(set(c.prog.qsh.values()))}")
    log(f"  compile took {summary['compile_seconds']:.0f}s")
    if do_quality and c.w is not None:
        log("[2/5] quality")
        hf = Path(model).is_dir()
        summary["quality"] = evaluate_quality(c, log=log, n_held=n_held, gen_len=40 if hf else 200,
                                              n_prompts=2 if hf else len(PROMPTS))
        log(f"  quality took {summary['quality']['eval_seconds']:.0f}s")
    if Path(model).is_dir():
        log("HuggingFace checkpoint: golden-model quality only (no RTL generation / simulation / synthesis)")
        (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        return c, summary
    log("[3/5] RTL generation")
    t0 = time.time()
    meta = rtl.generate(c.prog, out, L=lanes, nmul=nmul)
    summary["rtl_gen_seconds"] = time.time() - t0
    meta["n_layers"], meta["vocab"] = c.cfg.n_layers, c.cfg.vocab_size
    summary["rtl"] = dict(files=meta["files"], ucode_ops=meta["n_instr"], rom_bits=sum(v["bits"] for v in meta["roms"].values()),
                          ram_bits=sum(meta["rams"].values()))
    log(f"  wrote {out}/ot_core.v ot_rom.v ot_ram.v + hex ({meta['n_instr']} microcode ops, "
        f"weight ROM {sum(meta['roms'][f'w{i}']['bits'] for i in range(lanes)):,} bits in {lanes} lane streams)")
    if do_sim:
        log("[4/5] CXXRTL simulation vs golden")
        summary["sim"] = run_rtl_sim(c, out, meta, n_steps=steps, log=log, trace_ops=trace_ops, opt=opt)
        summary["sim"].pop("mismatches", None)
    if do_synth:
        log("[5/5] Yosys synthesis (ROM/RAM blackboxes)")
        t0 = time.time()
        res = synth.synthesize(out, meta)
        summary["synth"] = res
        summary["synth_seconds"] = time.time() - t0
        log(synth.format_report(res))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    cleanup(out)
    return c, summary


def cleanup(out):
    """Remove bulky regenerable build products (CXXRTL model, binaries)."""
    for pat in ("design.cc", "design.h", "sim.bin", "sim_out.txt", "stat_*.json", "rom_*.bin"):
        for f in Path(out).glob(pat):
            f.unlink()
