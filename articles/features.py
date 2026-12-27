"""Capture the exact final-projection input and raw residual for short and long context."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass
class Features:
    # B articles x 4 blocks x 96 positions
    residual: torch.Tensor
    inputs: torch.Tensor
    target: torch.Tensor
    retained: torch.Tensor


def extract(core, ids, *, keys=True):
    """Capture vectors just before final normalization, including every token."""
    current = {}

    def record(key):
        def hook(mod, args):
            current[key] = args[0].detach()

        return hook

    handles = []
    try:
        handles.append(core.norm.register_forward_pre_hook(record("r")))
        if keys:
            handles.append(core.layers[-1].mlp.down_proj.register_forward_pre_hook(record("z")))
        core(input_ids=ids, use_cache=False)
        return current["r"], current.get("z")
    finally:
        for handle in handles:
            handle.remove()


def capture(engine, blocks, table, *, paired=False):
    if blocks.ndim != 3 or tuple(blocks.shape[1:]) != (4, 128):
        raise ValueError("Expected 4 blocks of 128 tokens")
    n = len(blocks)
    tokens = torch.as_tensor(blocks, device=engine.dev, dtype=torch.int64)
    engine.pace()
    residual, inputs = extract(engine.core, tokens.reshape(-1, 128))
    engine.pace()
    retained, earlier = extract(engine.core, tokens.reshape(n, -1), keys=paired)

    # Target 32 is predicted by the hidden vector at 31. Never use the current
    # token's vector for its own prediction. Ignore the cross-block boundary.
    def view(mat):
        return mat.reshape(n, 4, 128, -1)[:, :, 31:127].contiguous()

    short = Features(view(residual), view(inputs), table.indices(tokens[:, :, 32:]), view(retained))
    if not paired:
        return short
    return short, Features(short.retained, view(earlier), short.target, short.retained)


class Vocabulary:
    """Full set of tokenizer IDs. Qwen pads the output projection with unused rows."""

    def __init__(self, engine):
        self.ids = torch.tensor(
            sorted(set(engine.tokenizer.get_vocab().values())), device=engine.dev, dtype=torch.long
        )
        self.eps = engine.eps
        weight = engine.model.lm_head.weight
        self.table = weight.index_select(0, self.ids)
        self.table.mul_(engine.core.norm.weight)
        if not torch.isfinite(self.table).all() or self.eps <= 0:
            raise ValueError("Invalid projection or normalization constant")

    def indices(self, tokens):
        result = torch.searchsorted(self.ids, tokens.contiguous())
        if int(result.max()) >= len(self.ids) or not torch.equal(self.ids[result], tokens):
            raise ValueError("Unknown token id")
        return result


def normalize(r, eps):
    return r * (r.square().mean(dim=-1, keepdim=True) + eps).rsqrt()


def probabilities(r, table, eps):
    return F.softmax(normalize(r, eps) @ table.T, dim=-1)


def gradient(r, table, eps, targets):
    """Analytic gradient of next-token log likelihood w.r.t. the raw residual."""
    p = probabilities(r, table, eps)
    e = table.index_select(0, targets) - (p @ table)
    inv = (r.square().mean(dim=1, keepdim=True) + eps).rsqrt()
    unit = r * inv
    return (e - unit * (unit * e).mean(dim=1, keepdim=True)) * inv


def positions(x):
    return x.reshape(-1, x.size(-1))


def gradients(feat, vocabulary, limit=192):
    out = torch.empty_like(feat.residual)
    grad = positions(out)
    r = positions(feat.residual)
    y = feat.target.reshape(-1)
    for i in range(0, len(r), limit):
        s = slice(i, i + limit)
        grad[s] = gradient(r[s], vocabulary.table, vocabulary.eps, y[s])
    if not torch.isfinite(out).all():
        raise ArithmeticError("Invalid feedback")
    return out
