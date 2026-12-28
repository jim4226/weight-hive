"""One shared update or a bank of stream-specific updates.

The last MLP is after the final attention layer. Its modified outputs never
enter later attention keys. The backbone can run once per history. Only the
head and this last linear map need to change after feedback.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from articles import features


WINDOW = 32
RATE = 0.003
CACHE_MASS = 0.01
SHARPNESS = 32.0


def components(z, r, axis):
    unit = F.normalize(z, dim=-1)
    key = unit - (unit * axis).sum(dim=-1, keepdim=True) * axis
    scale = r.norm(dim=-1, keepdim=True) / z.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return key, scale


def size(key, value):
    """Frobenius norm of V^T K without constructing an H x D matrix."""
    kk = key @ key.transpose(-1, -2)
    vv = value @ value.transpose(-1, -2)
    return (kk * vv).sum((-1, -2)).clamp_min(0).sqrt()


@dataclass
class Bank:
    keys: torch.Tensor
    values: torch.Tensor
    multiplier: torch.Tensor

    @classmethod
    def matched(cls, keys, values, target):
        multiplier = target / size(keys, values).clamp_min(1e-12)
        return cls(keys, values, multiplier)

    def apply(self, queries):
        return ((queries @ self.keys.transpose(-2, -1)) @ self.values) * self.multiplier[
            ..., None, None
        ]

    def dense(self, *index):
        return (self.values[index].T @ self.keys[index]) * self.multiplier[index]


def append(history, addition):
    return torch.cat((history[:, :, 1:], addition.unsqueeze(2)), dim=2)


@dataclass
class History:
    axis: torch.Tensor
    key: torch.Tensor
    scale: torch.Tensor
    shared: torch.Tensor
    own: torch.Tensor
    fixed_gradient: torch.Tensor
    vectors: torch.Tensor
    tokens: torch.Tensor

    @classmethod
    def seed(cls, z, r, observed, gradient):
        """Use only a completed warm-up segment [batch, lane, time, dim]."""
        if (
            z.ndim != 4
            or z.shape[:2] != (len(z), 4)
            or z.size(2) < WINDOW
            or (
                z.shape[:-1] != r.shape[:-1]
                or r.shape != gradient.shape
                or observed.shape != z.shape[:-1]
            )
        ):
            raise ValueError("Four streams with aligned warm-up data required")
        axis = F.normalize(F.normalize(z, dim=-1).mean(dim=2), dim=-1)
        take = (slice(None), slice(None), slice(-WINDOW, None))
        k, s = components(z[take], r[take], axis[:, :, None])
        v = F.normalize(gradient[take], dim=-1) * s
        return cls(axis, k, s, v, v, v, F.normalize(r[take], dim=-1), observed[take].clone())

    def banks(self):
        # No dependence on the outcomes of the upcoming four predictions.
        typical = (self.key.square().sum(-1) * self.scale.squeeze(-1).square()).sum(-1).mean(1)
        strength = RATE * typical.sqrt()
        write = Bank.matched(self.key.flatten(1, 2), self.shared.flatten(1, 2), strength)
        call = Bank.matched(self.key, self.own, strength[:, None])
        stale = Bank.matched(self.key, self.fixed_gradient, strength[:, None])
        return write, call, stale

    def advance(self, z, r, observed, gradient):
        if gradient.shape != (3, *r.shape) or observed.shape != r.shape[:-1]:
            raise ValueError("Expected feedback from all four streams")
        k, s = components(z, r, self.axis)
        base, shared, own = F.normalize(gradient, dim=-1) * s
        self.key = append(self.key, k)
        self.scale = append(self.scale, s)
        self.shared = append(self.shared, shared)
        self.own = append(self.own, own)
        self.fixed_gradient = append(self.fixed_gradient, base)
        self.vectors = append(self.vectors, F.normalize(r, dim=-1))
        self.tokens = append(self.tokens, observed)

    def cache(self, r, probs):
        """Linear interpolation, accumulating repeated IDs exactly once."""
        sim = (F.normalize(r, dim=-1).unsqueeze(2) * self.vectors).sum(-1)
        mass = F.softmax(sim * SHARPNESS, dim=-1) * CACHE_MASS
        # Sort and sum small runs without atomic scatter-add ordering.
        tokens, order = self.tokens.sort(dim=-1, stable=True)
        eq = tokens.unsqueeze(-1) == tokens.unsqueeze(-2)
        total = (eq * mass.gather(-1, order).unsqueeze(2)).sum(-1)
        delta = torch.zeros_like(probs[0])
        # Each duplicate carries the same pre-summed probability.
        delta.scatter_(-1, tokens, total)
        return (1 - CACHE_MASS) * probs + delta


def alternatives(banks, initial, z, r):
    """Return the baseline, four update heads and all three incorrect specialist reads."""
    write, call, stale = banks
    choices = call.apply(z[:, None, :, :])  # batch, owner, query, H
    lanes = torch.arange(4, device=z.device)

    def other(offset):
        return r + choices[:, (lanes + offset) % 4, lanes]

    return torch.stack(
        (
            r,
            r + write.apply(z),
            other(0),
            r + stale.apply(z.unsqueeze(-2)).squeeze(-2),
            r + initial.apply(z.unsqueeze(-2)).squeeze(-2),
            other(1),
            other(2),
            other(3),
        )
    )


def gradients(residual, prob, targets, vocab):
    """After the four reveals, differentiate each method's own log score."""
    e = vocab.table[targets] - prob @ vocab.table
    inv = (residual.square().mean(-1, keepdim=True) + vocab.eps).rsqrt()
    u = residual * inv
    return (e - u * (u * e).mean(-1, keepdim=True)) * inv


@dataclass
class Prediction:
    raw: torch.Tensor
    probs: torch.Tensor
    log_probs: torch.Tensor
    leader: torch.Tensor
    posterior: torch.Tensor

    def observe(self, tokens, vocab):
        ids = tokens.unsqueeze(0).unsqueeze(-1).expand(*self.log_probs.shape[:-1], 1)
        scores = self.log_probs.gather(-1, ids).squeeze(-1)
        winners = self.log_probs.argmax(dim=-1) == tokens
        updates = gradients(self.raw[:3], self.probs[:3], tokens, vocab)
        return scores, winners, updates


def predict(banks, initial, history, z, r, logmass, vocab):
    """No current targets in this function, including in the routing logic."""
    raw = alternatives(banks, initial, z, r)
    logits = features.normalize(raw, vocab.eps) @ vocab.table.T
    logq = F.log_softmax(logits, dim=-1)
    prob = logq.exp()
    cached = history.cache(r, prob[:3:2])
    weights = logmass.softmax(dim=0)
    top = logmass.argmax(dim=0)
    leader = logq[:3].gather(0, top[None, :, :, None].expand(1, *top.shape, logq.size(-1)))[0]
    mix = (prob[:3] * weights.to(prob.dtype).unsqueeze(-1)).sum(0)
    flat = prob[:3].mean(dim=0)
    logp = torch.cat(
        [logq, cached.log(), flat.log().unsqueeze(0), mix.log().unsqueeze(0), leader.unsqueeze(0)]
    )
    return Prediction(raw, prob, logp, top, weights)
