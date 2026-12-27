"""A single enrollment. Route anonymous prefixes before revealing the continuations."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch

from articles import adapt, features, fit, signal
from . import signals

STEP = 0.01
SCALES = (0.001, 0.003, STEP, 0.03)
VISIBLE = 32
SCORED = 96
TAIL = slice(VISIBLE - 1, -1)


@dataclass
class Tool:
    change: adapt.Updates
    enrollment: torch.Tensor
    memory: torch.Tensor
    observed: torch.Tensor
    profile: signals.Summary

    def alter(self, z):
        return self.change.proposals(z)[:, 0]

    def bytes_used(self):
        def size(t):
            return t.numel() * t.element_size()

        return dict(
            delta=size(self.change.key) + size(self.change.value),
            text=size(self.enrollment),
            memory=size(self.memory) + size(self.observed),
            features=signals.state_bytes(self.profile),
        )


def tokens(raw, device, width):
    if (
        not isinstance(raw, np.ndarray)
        or raw.dtype.kind not in "iu"
        or raw.ndim != 2
        or raw.shape[1] != width
        or len(raw) < 1
        or len(raw) > 4
        or raw.min() < 0
    ):
        raise ValueError("Unexpected input length or type")
    return torch.as_tensor(raw.astype(np.int64, copy=True), device=device, dtype=torch.long)


@torch.inference_mode()
def enroll(engine, vocab, blocks):
    ids = tokens(blocks, engine.dev, 128)
    if len(ids) != 2:
        raise ValueError("Need two enrollment blocks")
    r, z = features.extract(engine.core, ids)
    y = vocab.indices(ids[:, VISIBLE:]).reshape(-1)
    previous = r[:, TAIL].reshape(2 * SCORED, -1).contiguous()
    x = z[:, TAIL].reshape(2 * SCORED, -1)
    g = features.gradient(previous, vocab.table, vocab.eps, y)
    correction = adapt.memory(x[None], previous[None], g[None], "center")
    if not torch.isfinite(correction.value).all():
        raise ArithmeticError("Invalid correction")
    profile = signals.prepare(blocks.reshape(-1), r.flatten(0, 1).cpu().numpy())
    return Tool(correction, ids.reshape(1, -1), previous, y, profile)


def prepend(engine, tool, ids):
    with_text = torch.cat([tool.enrollment.expand(len(ids), -1), ids], dim=1)
    h, _ = features.extract(engine.core, with_text, keys=False)
    return h[:, -ids.shape[1] :]


def similarities(tool, prefixes, hidden):
    rows = hidden.cpu().numpy()
    return np.stack(
        [signals.extract(tool.profile, p, r) for p, r in zip(prefixes, rows, strict=True)]
    )


def prefix_advantage(vocab, ids, r, alternative):
    """Mean improvement on visible tokens 2 to 32, never on a scored target."""
    if r.shape != alternative.shape or ids.shape[1] != VISIBLE or r.shape[:2] != ids.shape:
        raise ValueError("Only anonymous prefixes may be probed")
    observed = vocab.indices(ids[:, 1:])
    old = adapt.measures(r[:, :-1], observed, vocab)[0]
    new = adapt.measures(alternative[:, :-1], observed, vocab)[0]
    return (old - new).mean(-1).cpu().numpy()


@torch.inference_mode()
def preview(engine, vocab, tool, prefixes, policies=("weights", "text")):
    """Every row is independent. This API cannot accept a full 128-token request."""
    ids = tokens(prefixes, engine.dev, VISIBLE)
    if not policies or not set(policies).issubset({"weights", "text"}):
        raise ValueError("Unknown preview type")
    r, z = features.extract(engine.core, ids)
    common = similarities(tool, prefixes, r)
    rows = {}
    for k in policies:
        other = r + STEP * tool.alter(z) if k == "weights" else prepend(engine, tool, ids)
        rows[k] = np.column_stack((common, prefix_advantage(vocab, ids, r, other)))
    return rows


def metrics(predictions, y):
    """Four sufficient statistics relative to untouched, short-context Qwen."""
    rows = {}
    unedited = predictions["leave"][1] == y
    for name, (loss, top) in predictions.items():
        if loss.shape != y.shape or top.shape != y.shape or not torch.isfinite(loss).all():
            raise ValueError("Invalid query values")
        good = top == y
        rows[name] = (
            torch.stack(
                (
                    loss.double().sum(1),
                    good.sum(1),
                    (good & ~unedited).sum(1),
                    (~good & unedited).sum(1),
                ),
                dim=1,
            )
            .cpu()
            .numpy()
        )
    return rows


def memory_outputs(r, z, y, tool, vocab, policy):
    def collect(delta=None):
        return [
            signal.observe(
                r[i],
                z[i],
                tool.memory,
                tool.observed,
                vocab,
                y[i],
                delta=None if delta is None else delta[i],
            )
            for i in range(len(y))
        ]

    def mixed(records, mass):
        both = [signal.blend(rec, amount) for rec, amount in zip(records, mass, strict=True)]
        return tuple(torch.stack(part) for part in zip(*both, strict=True))

    base = collect()
    x = torch.cat([s.signals for s in base], 0)
    masses = fit.predict(policy, x.cpu().numpy())[1].reshape(len(r), -1)
    return dict(
        cache=mixed(base, [0.1] * len(y)),
        adaptive=mixed(base, masses),
        combined=mixed(collect(0.003 * tool.alter(z)), masses),
    )


@torch.inference_mode()
def alternatives(engine, vocab, tool, queries, policy):
    """Only called after routing. Returns scores for counterfactual comparisons."""
    ids = tokens(queries, engine.dev, 128)
    y = vocab.indices(ids[:, VISIBLE:])
    r, z = features.extract(engine.core, ids)
    r, z = r[:, TAIL], z[:, TAIL]

    def score(raw):
        return adapt.measures(raw, y, vocab)

    effect = tool.alter(z)
    guesses = {"leave": score(r)}
    for scale in SCALES:
        guesses[f"w{scale}"] = score(r + scale * effect)
    engine.pace()
    guesses["text"] = score(prepend(engine, tool, ids)[:, TAIL])
    guesses.update(memory_outputs(r, z, y, tool, vocab, policy))
    return metrics(guesses, y)


def anonymize(pair, rng):
    if pair.shape != (2, 4, 128):
        raise ValueError("Need an article pair")
    order = rng.permutation(4)
    chunks = pair[:, 2:].reshape(4, 128)[order].copy()
    # Keep this mask on the evaluation side. No earlier response influences the gate.
    return pair[0, :2].copy(), chunks, order < 2
