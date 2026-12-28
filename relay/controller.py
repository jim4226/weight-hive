"""Turn a specialist's correction into a session-local bias on the shared scores."""

from __future__ import annotations

import numpy as np

from handoff.policy import Guard, check_logits, softmax


class Relay(Guard):
    """One independent controller per batch row. Supply scores in a common label order.

    predict calls fetch(indices) exactly once if at least one row asks for advice.
    The callback returns raw class scores or log-probabilities for just those rows.
    Each observe accepts one integer per row, with -1 denoting missing feedback.
    Use a new instance at a session boundary. No raw text or IDs are needed.

    mode="copy" reuses the average logit correction after the budget runs out.
    "disagree" spends later calls only if adding that correction changes the choice.
    "repeat" and "drop" are controls, reusing a whole answer or removing the tool.
    A cap of None means no budget limit. Use 0 and mode="drop" for no tool.
    """

    MODES = ("copy", "disagree", "repeat", "drop")

    def __init__(self, rows, classes, *, cap=1, mode="copy", rule=None, threshold=0.05):
        super().__init__(rows, classes, rate=0.0, threshold=threshold)
        if mode not in self.MODES:
            raise ValueError("Unknown reuse rule")
        if cap is not None and (type(cap) is not int or cap < 0 or (not cap and mode != "drop")):
            raise ValueError("Use a positive integer cap, None, or zero with drop")
        self.cap = cap
        self.mode = mode
        self.calls = np.zeros(rows, dtype=np.int64)
        self.corrective = np.zeros_like(self.bias)
        self.called = np.zeros(rows, dtype=bool)
        self.active = np.ones(rows, dtype=bool)
        self.update = (
            0.5 * np.eye(classes) if rule is None else np.array(rule, dtype=np.float64, copy=True)
        )
        if self.update.shape != (classes, classes) or not np.isfinite(self.update).all():
            raise ValueError("Supply one finite square matrix matching the class count")

    def _changes_winner(self, start, rows):
        # No current specialist score is available for this decision.
        z = start[rows]
        w = softmax(self.logmass[rows])
        shared = softmax(z)
        personal = softmax(z + self.bias[rows])
        cached = softmax(z + self.corrective[rows])
        local = w[:, 0:1] * shared + w[:, 1:2] * personal
        blended = local + w[:, 2:3] * cached
        return local.argmax(1) != blended.argmax(1)

    def predict(self, logits, fetch, *, active=None):
        """Inactive rows represent completed sessions in a padded batch."""
        if self.pending is not None:
            raise RuntimeError("Call observe first")
        start = check_logits(logits, self.bias.shape)
        use = self.active if active is None else np.asarray(active)
        if use.shape != self.active.shape or use.dtype.kind != "b" or (use & ~self.active).any():
            raise ValueError("Pass a Boolean mask without reactivating a completed row")
        budget = np.ones_like(use) if self.cap is None else self.calls < self.cap
        wanted = self.alive & use & (softmax(self.logmass)[:, 2] >= self.threshold)
        if self.mode == "drop":
            wanted &= budget
        ask = wanted & budget
        if self.mode == "disagree":
            again = np.flatnonzero(ask & (self.calls > 0))
            if len(again):
                ask[again] = self._changes_winner(start, again)
        ids = np.flatnonzero(ask)
        if len(ids):
            response = check_logits(fetch(ids.copy()), (len(ids), start.shape[1]))
            if self.mode in ("copy", "disagree"):
                delta = response - start[ids]
                # Log scores can include an arbitrary common shift per request.
                delta = delta - delta.mean(axis=1, keepdims=True)
                old = self.corrective[ids]
                next_bias = old + (delta - old) / (self.calls[ids, None] + 1)
                if not np.isfinite(next_bias).all():
                    raise ValueError("Non-finite specialist adjustment")
                self.corrective[ids] = next_bias
            elif self.mode == "repeat":
                self.corrective[ids] = response

        def supplied(rows):
            if self.mode == "repeat":
                values = self.corrective[rows]
            else:
                values = start[rows] + self.corrective[rows]
            if len(ids):
                values[ask[rows]] = response
            return values

        self.active = use.copy()
        self.alive = wanted
        self.called = ask
        self.calls += ask
        return super().predict(start, supplied)

    def observe(self, labels):
        if self.pending is None:
            raise RuntimeError("No pending prediction")
        target = np.asarray(labels)
        if target.shape != self.active.shape or (target[~self.active] != -1).any():
            raise ValueError("A completed row must have no feedback")
        fresh = self.pending[1]
        super().observe(target)
        fed = np.flatnonzero(target >= 0)
        if len(fed):
            residual = -fresh[fed]
            residual[np.arange(len(fed)), target[fed]] += 1
            self.bias[fed] += residual @ self.update
