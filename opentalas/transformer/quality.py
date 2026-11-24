"""Quality metrics: perplexity, greedy generation, next-token top-1 agreement (float vs ECSQ vs integer golden)."""
from __future__ import annotations

import numpy as np

from .model import FloatModel
from .golden import GoldenCore


def _logsoftmax(l):
    l = l - l.max()
    return l - np.log(np.exp(l).sum())


def float_logits_fn(model: FloatModel):
    def run(ids):
        c = model.new_cache()
        return np.array([model.step(t, p, c) for p, t in enumerate(ids)])
    return run


def golden_logits_fn(core: GoldenCore, logit_scale=4096.0):
    def run(ids):
        core.reset_cache()
        return np.array([core.step(t, p)["logits"] / logit_scale for p, t in enumerate(ids)])
    return run


def perplexity(logits_fn, seqs):
    nll, n = 0.0, 0
    for ids in seqs:
        lg = logits_fn(ids[:-1])
        for p in range(len(ids) - 1):
            nll -= _logsoftmax(lg[p])[ids[p + 1]]
            n += 1
    return float(np.exp(nll / n))


def greedy(step_fn, prompt, n_new, ctx=10 ** 9):
    """step_fn(token, pos) -> logits. Returns generated ids (prompt excluded)."""
    out, lg = [], None
    for p, t in enumerate(prompt):
        lg = step_fn(t, p)
    tok = int(np.argmax(lg))
    for i in range(n_new):
        out.append(tok)
        p = len(prompt) + i
        if p >= ctx:
            break
        lg = step_fn(tok, p)
        tok = int(np.argmax(lg))
    return out


def top1_agreement(ref_step_factory, test_step_factory, sequences):
    """Teacher-forced top-1 agreement of two models on token sequences."""
    agree = tot = 0
    for ids in sequences:
        a, b = ref_step_factory(), test_step_factory()
        for p, t in enumerate(ids[:-1]):
            agree += int(np.argmax(a(t, p)) == np.argmax(b(t, p)))
            tot += 1
    return agree / tot, tot


def float_stepper(model: FloatModel):
    def factory():
        c = model.new_cache()
        return lambda t, p: model.step(t, p, c)
    return factory


def golden_stepper(core: GoldenCore, logit_scale=4096.0):
    def factory():
        core.reset_cache()
        return lambda t, p: core.step(t, p)["logits"] / logit_scale
    return factory
