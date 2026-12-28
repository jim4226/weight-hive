"""Compute or replay full-vocabulary predictions under compact updates."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from hive.live_check import merged
from hive.online_data import FeatureReader
from prospect import pace
from prospect.decide import Voter, vote

from .engine import BLOCK, advance, empty

BATCH = 8


def prompt(row, alternate=False, examples=()):
    def pair(unit, name):
        return "Request: " + unit["text"] + "\nField: " + unit[name] + "\nValue:"

    parts = [
        (
            "Copy the one word in the request that supplies the field value. "
            "Keep the original spelling and capitalization. Reply with that word alone."
        )
    ]
    parts.extend(pair(r, "field") + " " + word for r, word in examples)
    parts.append(pair(row, "alternate" if alternate else "field"))
    return "\n\n".join(parts)


@dataclass
class Rows:
    z: np.ndarray
    r: np.ndarray

    def __getitem__(self, i):
        return Rows(self.z[i], self.r[i])


def extract(machine, text):
    """Keep batch members and grouping fixed within a use, key and display."""
    if len(text) % BATCH:
        raise ValueError("Only full batches")
    z, r = [], []
    with FeatureReader(machine.core) as reader:
        for j in range(0, len(text), BATCH):
            encoded = machine.encode(text[j : j + BATCH])
            if encoded.input_ids.shape[1] > 512:
                raise ValueError("Unexpected prompt size")
            features = reader(encoded)
            z.append(features.z)
            r.append(features.residual)
    return Rows(np.vstack(z), np.vstack(r))


def capture_one(machine, turns, y):
    if len(turns) != 80 or len(y) != 48:
        raise ValueError("Wrong size")
    demos = [(turns[i], machine.tokenizer.decode([y[i]])) for i in (0, 1)]
    fit = extract(machine, [prompt(r) for r in turns[:48]])
    rows = [
        extract(machine, [prompt(r, v, e) for r in turns[48:]])
        for e in ((), demos)
        for v in (False, True)
    ]
    return {
        "z": fit.z,
        "r": fit.r,
        "test_z": np.stack([a.z for a in rows]),
        "test_r": np.stack([a.r for a in rows]),
    }


def active_rms(r, eps):
    return np.sqrt(
        np.mean(np.square(r, dtype=np.float64), axis=-1, keepdims=True) + eps
    )


class Readout:
    def __init__(self, machine):
        self.m = m = machine
        self.head = m.model.lm_head.weight.detach().float()
        self.gamma = m.core.norm.weight.detach().double().cpu().numpy()
        if m.model.lm_head.bias is not None or len(self.head) < 150000:
            raise ValueError("Expected complete Qwen vocabulary and no bias")
        self.pulse = m.torch.nn.Identity()
        pace.throttle(SimpleNamespace(dev=m.dev, torch=m.torch, core=self.pulse))
        self.calls = 0

    def scores(self, rows, state):
        # Sorting by score is unchanged by the positive *updated* RMS divisor.
        # The fit convention uses the original RMS scale.
        m = self.m
        self.calls += 1
        if self.calls % 16 == 0:
            self.pulse(0)
        h = state.apply(rows.z, rows.r)
        x = np.asarray((h / active_rms(rows.r, m.eps)) * self.gamma, dtype=np.float32)
        return m.torch.from_numpy(x).to(m.dev) @ self.head.T

    def predict(self, rows, state):
        return self.scores(rows, state).argmax(-1).cpu().numpy()

    def candidate(self, rows, y, parent, limit):
        m = self.m
        scores = self.scores(rows, parent)
        if len(scores) != BLOCK or not m.torch.isfinite(scores).all().item():
            raise ArithmeticError("Invalid vocabulary scores")
        k = m.torch.arange(BLOCK, device=m.dev)
        pos = m.torch.as_tensor(y, device=m.dev, dtype=m.torch.long)
        good = scores[k, pos].double()
        scores[k, pos] = -m.torch.inf
        alt = scores.argmax(1)
        margin = good - scores[k, alt].double()
        diff = self.head[pos].double() - self.head[alt].double()
        g = diff.cpu().numpy() * self.gamma
        x = rows.z / active_rms(rows.r, m.eps)
        return advance(parent, x, g, margin.cpu().numpy(), limit)


class Learner:
    """One training fold. Only the practice split for its twelve keys is provided."""

    def __init__(self, output, voter, rows, y):
        m = output.m
        self.output = output
        self.voter = voter
        self.limit = (
            0.02 * m.torch.linalg.vector_norm(m.weight.detach().double()).item()
        )
        self.initial = empty(*m.weight.shape)
        self.rows = rows
        self.y = y
        if rows.keys() != y.keys() or any(
            len(y[k]) != 48 or len(rows[k].r) != 48 for k in rows
        ):
            raise ValueError("Unexpected practice set")

    def choose(self, state, counts):
        def logits(menu):
            z, r = self.voter.features(menu)
            h = state.apply(z, r)
            denom = active_rms(h, self.output.m.eps)
            return (h @ self.voter.readout.T) / denom

        return vote(logits(counts), logits((counts[0],) * 3))

    def fit(self, state, d):
        return self.output.candidate(
            self.rows[d][:BLOCK], self.y[d][:BLOCK], state, self.limit
        )

    def hits(self, state, d, old):
        current = self.rows[d][BLOCK:]
        response = self.output.predict(current, state)
        local = (response == self.y[d][BLOCK:]).reshape(2, BLOCK)
        if not old:
            return local, np.zeros((2, 0), dtype=bool)
        indices = [(j, start + p) for start in (16, 32) for j, p in old]
        rows = Rows(
            np.stack([self.rows[j].z[p] for j, p in indices]),
            np.stack([self.rows[j].r[p] for j, p in indices]),
        )
        recalled = self.output.predict(rows, state)
        correct = recalled == np.array([self.y[j][p] for j, p in indices])
        return local, correct.reshape(2, len(old))


def physical(machine, output, train, practice, inputs):
    """Install each domain's first proposal and independently run the transformer."""
    model = Learner(output, Voter(machine), train, practice)
    m = machine
    mismatch, restores = 0, 0
    for d in range(16):
        state = model.fit(model.initial, d)
        expected = output.predict(train[d][16:24], state)
        queries = [prompt(row) for row in inputs[d][16:24]]
        delta = m.torch.from_numpy(state.left.T @ state.right).to(
            m.dev, dtype=m.weight.dtype
        )
        with merged(m.weight, delta):
            h = m.core(**m.encode(queries), use_cache=False).last_hidden_state[:, -1, :]
            got = (h.float() @ output.head.T).argmax(-1).cpu().numpy()
        m.restored()
        restores += 1
        mismatch += int((got != expected).sum())
    return {"installed": BATCH * 16, "mismatches": mismatch, "restorations": restores}
