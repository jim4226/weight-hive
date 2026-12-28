"""Closed-loop session paths with a supplied key that may be wrong."""

from __future__ import annotations

import numpy as np

from .policy import Guard, softmax

LENGTH = 32
COHORTS = 22
CAL_SEED = 90511
TEST_SEED = 90512
STRENGTHS = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0)
MIXES = tuple(i / 10 for i in range(11))
LIMIT = 0.05
BANDS = ("first4", "next12", "last16")
METHODS = (
    "shared",
    "call",
    "static",
    "fresh",
    "uniform",
    "two",
    "pick",
    "guard_two",
    "three",
    "guard",
)
FEEDBACK = {"every": 1, "quarter": 4}


def orders(readers, seed):
    """Shuffle within each reader. Every vote is scored once per condition."""
    rng = np.random.default_rng(seed)
    groups = np.array_split(rng.permutation(67), COHORTS)
    for members in groups:
        seq = []
        for identifier in members:
            rows = rng.permutation(np.flatnonzero(readers == identifier))
            if not len(rows):
                raise ValueError("Reader without feedback")
            for start in range(0, len(rows), LENGTH):
                part = rows[start : start + LENGTH]
                seq.append(np.pad(part, (0, LENGTH - len(part)), constant_values=-1))
        yield np.stack(seq)


def offers(z, examples):
    table = z[:, None, :] + examples.offsets[None, :, :]
    score = table + np.einsum("nri,rij->nrj", softmax(table), examples.tools)
    return score.reshape(-1, score.shape[-1])


def feed(examples, order):
    """Every row is presented under its right key and each possible wrong key."""
    k, n = examples.offsets.shape
    for i, part in enumerate(order.T):
        valid = part >= 0
        ids = np.where(valid, part, 0)
        z = examples.common[ids]
        good = (examples.readers[ids, None] == np.arange(k)[None, :]) & valid[:, None]
        wrong = (~good) & valid[:, None]
        shared = np.repeat(z, k, axis=0)
        profile = offers(z, examples)
        mask = np.stack([good.ravel(), wrong.ravel()])
        y = np.repeat(examples.labels[ids], k)
        yield i, shared, profile, mask, y


def tune(examples):
    logs = np.zeros(len(MIXES))
    errors = np.zeros(len(STRENGTHS))
    n = 0
    for order in orders(examples.readers, CAL_SEED):
        shifts = np.zeros((len(STRENGTHS), len(order), examples.common.shape[1]))
        for i, common, stored, mask, labels in feed(examples, order):
            k = len(examples.offsets)
            # No reader IDs are inputs to either predictor.
            base = softmax(common)
            expert = softmax(stored)
            fresh = softmax(common[None, ::k] + shifts)
            b = np.arange(len(common))
            p = base[b, labels]
            q = expert[b, labels]
            for j, a in enumerate(MIXES):
                loss = -np.log(p * (1 - a) + q * a)
                logs[j] += (loss[mask[0]].sum() + loss[mask[1]].sum() / (k - 1)) / 2
            valid = np.flatnonzero(order[:, i] >= 0)
            y = labels[::k][valid]
            errors += -np.log(fresh[:, valid, y]).sum(1)
            rate = np.array(STRENGTHS)
            shifts[:, valid] -= rate[:, None, None] * fresh[:, valid]
            shifts[:, valid, y] += rate[:, None]
            n += len(valid)
    if n != len(examples.labels):
        raise RuntimeError("Validation count")
    return dict(
        n=n,
        static_loss=(logs / n).tolist(),
        fresh_loss=(errors / n).tolist(),
        fraction=MIXES[int(logs.argmin())],
        rate=STRENGTHS[int(errors.argmin())],
    )


def policies(rows, classes, rate):
    return {
        m: Guard(rows, classes, rate=rate, threshold=threshold, learn=learn)
        for m, threshold, learn in (
            ("two", 0.0, False),
            ("guard_two", LIMIT, False),
            ("three", 0.0, True),
            ("guard", LIMIT, True),
        )
    }


def forecast(states, common, stored, fraction):
    """No upcoming feedback in the prediction API."""
    seq = len(common)
    all_rows = np.ones(seq, dtype=bool)
    none = np.zeros_like(all_rows)

    def lookup(indices):
        return stored[indices]

    lead = states["two"].logmass[:, 2] > states["two"].logmass[:, 0]
    pred = {
        m: (policy.predict(common, lookup), policy.alive.copy()) for m, policy in states.items()
    }
    base, fresh, local = states["three"].pending
    pred.update(
        shared=(base, none),
        call=(local, all_rows),
        static=(base * (1 - fraction) + local * fraction, all_rows if fraction else none),
        fresh=(fresh, none),
        uniform=(0.25 * base + 0.25 * fresh + 0.5 * local, all_rows),
        pick=(np.where(lead[:, None], local, base), all_rows),
    )
    return pred


def score_one(order, examples, params, period):
    states = policies(len(order) * len(examples.offsets), examples.common.shape[1], params["rate"])
    # [position band, routing scenario, policy, value]
    count = np.zeros((3, 2, len(METHODS), 5))
    for i, common, stored, mask, y in feed(examples, order):
        pred = forecast(states, common, stored, params["fraction"])
        shared = pred["shared"][0].argmax(1) == y
        step = 0 if i < 4 else (1 if i < 16 else 2)
        for j, m in enumerate(METHODS):
            probabilities, called = pred[m]
            agree = probabilities.argmax(1) == y
            loss = -np.log(probabilities[np.arange(len(y)), y])
            report = np.stack([loss, agree, agree & ~shared, ~agree & shared, called], axis=1)
            for s, active in enumerate(mask):
                count[step, s, j] += report[active].sum(0)
        observe = np.where(mask.any(0) & ((i + 1) % period == 0), y, -1)
        for p in states.values():
            p.observe(observe)
    out = dict(sessions=len(order), judgments=int((order >= 0).sum()), stages={})
    for i, name in enumerate(BANDS):
        rows = order[:, (slice(0, 4), slice(4, 16), slice(16, None))[i]]
        stage = dict(n=int((rows >= 0).sum()))
        for arm, table in zip(("right", "wrong"), count[i], strict=True):
            stage[arm] = {
                m: [float(x[0]), *map(int, x[1:])] for m, x in zip(METHODS, table, strict=True)
            }
        out["stages"][name] = stage
    return out
