"""Optional online learning of the three-way decision inside the same projection.

The response of the A/B numerator to the new directions is zero by construction.
Only the deployment vote is trained from held-back practice. This is an ablation,
separate from the primary test of whether to accept a change.
"""

from __future__ import annotations

import numpy as np
from .decide import REVERSE, vote


def directions(d, readout):
    """Right inverse for digit readout, constrained to the null space of d."""
    rows = np.vstack([d, readout])
    return np.linalg.solve(rows @ rows.T, rows)[1:].T


def combined(observed, control):
    a = observed - control
    aligned = np.take_along_axis(a, REVERSE, axis=1).mean(0)
    return aligned - aligned.mean()


def logits_grad(z, r, h0, readout, eps):
    scale2 = np.mean(r * r, axis=1, keepdims=True) + eps
    scale = np.sqrt(scale2)
    logits = (r @ readout.T) / scale
    jac = (readout @ h0)[None, :, :] / scale[:, :, None]
    jac -= logits[:, :, None] * ((r @ h0) / (r.shape[1] * scale2))[:, None, :]
    # Align the answer digits with their semantic actions before averaging.
    aligned = jac[np.arange(len(z))[:, None], REVERSE, :]
    slope = np.einsum("ijk,il->jkl", aligned, z) / len(z)
    return logits, slope - slope.mean(0, keepdims=True)


class Student:
    """Predict, evaluate on separate practice, then take a damped Gauss-Newton step."""

    def __init__(self, voter, budget, trace=False):
        self.voter = voter
        self.bank = directions(voter.machine.d, voter.readout)
        self.metric = self.bank.T @ self.bank
        self.budget = budget
        self.state = np.zeros((3, voter.machine.weight.shape[1]), np.float64)
        self.shadow = []
        self.states = [] if trace else None

    def part(self, u, counts):
        z, r = self.voter.features(tuple(counts))
        h = r + np.outer(z @ u, self.voter.axis) + (z @ self.state.T) @ self.bank.T
        return logits_grad(z, h, self.bank, self.voter.readout, self.voter.machine.eps)

    def choose(self, u, counts):
        if self.states is not None:
            self.states.append(self.state)
        self.shadow.append(self.voter.choose(u, counts))
        logits, slope = self.part(u, counts)
        zero, base = self.part(u, (counts[0],) * 3)
        self.current = combined(logits, zero)
        self.slope = (slope - base).reshape(3, -1)
        return vote(logits, zero)

    def learn(self, rewards):
        dest = np.asarray(rewards, dtype=float)
        dest = (dest - dest.mean()) / 4
        J = self.slope
        gram = J @ J.T
        scale = np.trace(gram) / 3
        if scale < 1e-14:  # all-equal control has exactly zero gradient
            return
        move = J.T @ np.linalg.solve(gram + 0.1 * scale * np.eye(3), dest - self.current)
        new = self.state + 0.3 * move.reshape(self.state.shape)
        norm = np.sqrt(np.sum(self.metric * (new @ new.T)))
        if not np.isfinite(norm):
            raise ArithmeticError("Invalid decision update")
        self.state = new * (self.budget / norm) if norm > self.budget else new
