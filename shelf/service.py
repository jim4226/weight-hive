"""Route a live prefix while the selected changes are installed in Qwen.

This is a single-user research context for one final feedforward projection.
Do not share an engine concurrently between contexts.
"""

from __future__ import annotations

from contextlib import contextmanager
from math import isfinite

import numpy as np
import torch

from articles import adapt
from blind import engine as one, live as cache, signals
from . import live, place


class Pending:
    """One private, single-use prefix cache and a choice made before the suffix."""

    def __init__(self, tool, state, cosine, route):
        self._tool = tool
        self._state = state
        self.route = int(route)
        self.cosine = cosine
        self.call = tool.mask >= 0 and bool(self.route & ~tool.mask)

    @torch.inference_mode()
    def finish(self, vocab, suffix):
        """Score the 96 tokens only after committing to the route."""
        self._tool.check()
        if self._state is None:
            raise RuntimeError("Prefix cache already consumed")
        if not isinstance(suffix, np.ndarray) or suffix.shape != (1, 96):
            raise ValueError("One continuation of 96 tokens required")
        ids = one.tokens(suffix, self._tool.engine.dev, 96)
        y = vocab.indices(ids)
        last_r, last_z, past = self._state
        self._state = None
        # Hidden state 31 predicts token 32, so only 95 new inputs are needed.
        more_r, more_z, _ = cache._cached(self._tool.engine.core, ids[:, :-1], self.call, past)
        r = torch.cat((last_r, more_r), dim=1)
        if self.call:
            z = torch.cat((last_z, more_z), dim=1)
            i = self.route.bit_length() - 1
            expert = self._tool.updates
            r = r + self._tool.step * ((z @ expert.key[i].T) @ expert.value[i])
        loss, top = adapt.measures(r, y, vocab)
        return dict(
            route=self.route,
            call=self.call,
            cosine=self.cosine.copy(),
            loss=loss[0].cpu().numpy(),
            top=top[0].cpu().numpy(),
            correct=int((top == y).sum()),
        )


class _Shelf:
    def __init__(self, engine, updates, profiles, mask, step, cutoff):
        self.engine = engine
        self.updates = updates
        self.profiles = profiles
        self.mask = mask
        self.step = step
        self.cutoff = cutoff
        # Recover the difference represented after FP32 rounding of the write.
        self.delta = (engine.weight.detach() - engine.original) if mask > 0 else None
        self.active = True

    def check(self):
        if not self.active:
            raise RuntimeError("The installed shelf has closed")

    @torch.inference_mode()
    def open(self, prefix):
        self.check()
        if not isinstance(prefix, np.ndarray) or prefix.shape != (1, 32):
            raise ValueError("One detached prefix of 32 tokens required")
        prefix = prefix.copy()
        ids = one.tokens(prefix, self.engine.dev, 32)
        r, z, kv = cache._cached(self.engine.core, ids, True)
        # A change to the very last down projection cannot affect its input or
        # the attention cache. Remove its effect on the routing features only.
        clean = r if self.delta is None else r - z @ self.delta.T
        hidden = clean[0].cpu().numpy()
        cosine = np.array([signals.extract(p, prefix[0], hidden)[1] for p in self.profiles])
        route = place.routes(cosine[None], self.cutoff)[0]
        return Pending(self, (r[:, -1:], z[:, -1:], kv), cosine, route)

    def score(self, vocab, query):
        if not isinstance(query, np.ndarray) or query.shape != (1, 128):
            raise ValueError("One 128-token request required")
        pending = self.open(query[:, :32].copy())
        return pending.finish(vocab, query[:, 32:].copy())


@contextmanager
def installed(engine, update, profiles, mask, step, cutoff):
    """Hold exactly one placement across requests. Restore on every exit path."""
    mask = place._integer(mask, -1, 15)
    if not isfinite(step) or step <= 0 or not isfinite(cutoff) or not -1 <= cutoff <= 1:
        raise ValueError("Invalid strength or cosine cutoff")
    if len(profiles) != 4 or any(not isinstance(p, signals.Summary) for p in profiles):
        raise ValueError("Expected four enrollment summaries")
    if not engine.restored() or getattr(engine, "_shelf_busy", False):
        raise RuntimeError("Use an idle, unchanged engine")
    with torch.no_grad():
        dense = update.dense(step)
        if (
            dense.shape != (4, *engine.weight.shape)
            or dense.dtype != engine.weight.dtype
            or dense.device != engine.weight.device
            or not torch.isfinite(dense).all()
        ):
            raise ValueError("Four compatible finite projection updates required")
    engine._shelf_busy = True
    try:
        with live._install(engine.weight, dense, mask):
            del dense
            if not torch.isfinite(engine.weight).all():
                raise ArithmeticError("Installed weights must be finite")
            shelf = _Shelf(engine, update, profiles, mask, step, cutoff)
            try:
                yield shelf
            finally:
                shelf.active = False
                shelf.delta = None
    finally:
        engine._shelf_busy = False
        if not engine.restored():
            raise RuntimeError("Original projection was not restored")
