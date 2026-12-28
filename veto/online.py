"""A second implementation. Predict first and accept a single revealed token per lane."""

from __future__ import annotations

import math
import torch
from articles import adapt, features
from blind.live import _cached

COLUMNS = (
    "leave",
    "write",
    "call",
    "preview",
    "revisit",
    "commit",
    "all",
    "all_write",
    "all_call",
    "all_routes",
)
CUTOFF = 0.40286773571748313


def _routing_weights(ll, best, done, frozen):
    """ll consists of previously revealed log probabilities, one column per path."""
    n = len(ll)
    masks = ll.new_zeros((n, len(COLUMNS), 7))
    masks[:, :3, :3] = torch.eye(3, device=ll.device, dtype=ll.dtype)
    masks[:, 3].scatter_(1, frozen[:, None], 1.0)
    # Normalize two candidate scores independently of the offline sigmoid rule.
    candidates = torch.stack((ll[:, 0] + math.log(2), ll.gather(1, best[:, None]).squeeze(1)), 1)
    posterior = candidates.softmax(1)
    masks[:, 4, 0] = posterior[:, 0]
    masks[:, 4].scatter_(1, best[:, None], posterior[:, 1:])
    crossing = (posterior.max(1).values >= 0.99) & (done < 0)
    current = torch.where(posterior[:, 0] >= posterior[:, 1], 0, best)
    done = torch.where(crossing, current, done)
    fixed = torch.nn.functional.one_hot(done.clamp(min=0), 7).double()
    masks[:, 5] = torch.where((done < 0)[:, None], masks[:, 4], fixed)
    prior = ll.new_tensor(
        [
            [2, 0, 0, 1, 1, 1, 1],
            [0, 2, 0, 1, 1, 1, 1],
            [0, 0, 2, 1, 1, 1, 1],
            [2 / 3, 2 / 3, 2 / 3, 1, 1, 1, 1],
        ]
    )
    masks[:, 6:] = (ll[:, None] + prior.log()).softmax(-1)
    return masks, done


class Feed:
    """No future token argument exists on forecast(). Only one forecast can be pending."""

    def __init__(self, rt, vocab, prefix, histories, nearest, dense):
        self.rt, self.vocab = rt, vocab
        n = len(prefix)
        if prefix.shape != (n, 32) or histories.shape != (4, 256) or nearest.shape != (n,):
            raise ValueError("Invalid visible input")
        if (
            not n
            or nearest.dtype != torch.long
            or int(nearest.min()) < 0
            or int(nearest.max()) > 3
            or dense.ndim != 3
            or dense.shape[0] != 4
            or not torch.isfinite(dense).all()
        ):
            raise ValueError("Invalid selection or weight change")
        self.n = n
        self.tick = 0
        self.pending = None
        self.done = torch.full((n,), -1, dtype=torch.long, device=prefix.device)
        self.extra = torch.zeros_like(self.done)
        # Compute actual matrices here. The study used factored key and value products.
        norms = dense.double().flatten(1).norm(dim=1)
        mean = norms.mean()
        total = dense.sum(0)
        denom = total.double().norm()
        if not torch.isfinite(denom) or min(float(norms.min()), float(denom)) <= 0:
            raise ValueError("Zero or nonfinite change")
        self.shared = total * (mean / denom).to(dense.dtype)
        self.local = (dense * (mean / norms).to(dense.dtype)[:, None, None])[nearest]
        packed = torch.cat(
            (histories[None].expand(n, -1, -1), prefix[:, None].expand(-1, 4, -1)), dim=-1
        )
        self.skv = self.lkv = None
        paths = self._step(prefix, packed.flatten(0, 1))
        y = vocab.indices(prefix[:, 1:])[:, None].expand(-1, 7, -1)
        loss, _ = adapt.measures(paths[:, :, :-1], y, vocab, max_tokens=64)
        self.ll = -loss.double().sum(-1)
        self.best = self.ll[:, 3:].argmax(-1) + 3
        self.gain = (self.ll[:, 3:] - self.ll[:, :1]) / 31
        self.frozen = torch.where(self.gain.max(-1).values >= CUTOFF, self.best, 0)
        self.state = paths[:, :, -1].contiguous()

    def _step(self, short, long):
        r, z, self.skv = _cached(self.rt.core, short, True, self.skv)
        raw, _, self.lkv = _cached(self.rt.core, long, False, self.lkv)
        size = short.shape[1]
        contexts = raw[:, -size:].reshape(len(short), 4, size, -1)
        a = r + z @ self.shared.T
        b = r + torch.bmm(z, self.local.transpose(1, 2))
        return torch.cat([torch.stack([r, a, b], 1), contexts], 1)

    def forecast(self):
        if self.pending is not None or self.tick >= 96:
            raise RuntimeError("Complete one step before the next prediction")
        weights, self.done = _routing_weights(self.ll, self.best, self.done, self.frozen)
        self.extra += (self.done < 0).long()
        u = features.normalize(self.state, self.vocab.eps)
        logp = (u @ self.vocab.table.T).log_softmax(-1)
        top = torch.bmm(weights.float(), logp.exp()).argmax(-1)
        self.pending = (logp, weights)
        return top

    def observe(self, raw):
        if self.pending is None:
            raise RuntimeError("Forecast before seeing a token")
        if raw.shape != (self.n,) or raw.dtype != torch.long:
            raise ValueError("Exactly one token per lane")
        logp, weights = self.pending
        y = self.vocab.indices(raw)
        evidence = logp.gather(-1, y[:, None, None].expand(-1, 7, 1)).squeeze(-1).double()
        ll = (weights.log() + evidence[:, None, :]).logsumexp(-1)
        self.ll = self.ll + evidence
        self.tick += 1
        self.pending = None
        if self.tick < 96:
            self.state = self._step(raw[:, None], raw.repeat_interleave(4)[:, None])[:, :, 0]
        return -ll


@torch.inference_mode()
def incremental(rt, vocab, prefix, histories, nearest, dense, reveal, pause=16):
    """reveal supplies a single actual token only after all choices have been made."""
    f = Feed(rt, vocab, prefix, histories, nearest, dense)
    winners = []
    losses = []
    for i in range(96):
        winners.append(f.forecast())
        losses.append(f.observe(reveal(i)))
        if pause and (i + 1) % pause == 0:
            rt.pace()
    y0 = torch.stack(losses, 1)
    y1 = torch.stack(winners, 1)
    if not torch.isfinite(y0).all():
        raise ArithmeticError("Invalid probabilities")
    return dict(
        scores={k: (y0[:, :, i], y1[:, :, i]) for i, k in enumerate(COLUMNS)},
        best=f.best,
        extra=f.extra,
        done=f.done,
        gain=f.gain,
        frozen=f.frozen,
    )
