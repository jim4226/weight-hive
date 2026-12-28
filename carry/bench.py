"""Score controllers in the noisy assignment task and isolated, correctly routed specialists."""

import numpy as np

from handoff.policy import softmax
from metastep.online import Session
from .runtime import Memory
from .model import features

NATIVE_SEED = 91011


def stack(maps):
    return tuple(
        np.stack([getattr(m, f) for m in maps]) for f in ("weights", "bias", "rho", "width")
    )


def group(order, data, fitted, rule, period):
    """Reuse the historical simultaneous all-key replay, with sparse specialist calls."""
    W, b, rho, width = fitted
    k = data.experts
    classes = data.z.shape[1]
    offer = np.tile(np.arange(k), len(order))
    size = len(offer)
    learners = {n: Session(size, rule) for n in Memory.METHODS}
    memories = {n: Memory(size, classes, n) for n in learners}
    sums = {n: np.zeros((2, 3)) for n in learners}
    cost = {n: 0 for n in learners}

    for t, part in enumerate(order.T, 1):
        idx = np.maximum(part, 0)
        src = np.repeat(idx, k)
        valid = np.repeat(part >= 0, k)
        right = data.key[src] == offer
        masks = (valid & right, valid & ~right)
        z = data.z[src]
        # The common function for the offered specialist was trained on other keys.
        mapped = np.einsum("nd,kdc->nkc", features(data.z[idx]), W) + b[None, :, :]
        delta = mapped.reshape(size, classes)
        y = data.y[src]
        known = np.where(valid & (period > 0 and t % period == 0), y, -1)
        for key, agent in learners.items():
            charged = np.zeros(size, dtype=bool)
            agent.alive[~valid] = False

            def specialist(rows):
                if charged[rows].any() or not valid[rows].all():
                    raise ValueError("Invalid specialist call")
                charged[rows] = True
                cost[key] += len(rows)
                return data.advice(src[rows], offer[rows])

            def advise(rows):
                fold = offer[rows]
                mix = {}
                if key in ("retry", "gate"):
                    w = softmax(agent.logmass[rows])
                    local = w[:, 0:1] * softmax(z[rows]) + w[:, 1:2] * softmax(
                        z[rows] + agent.bias[rows]
                    )
                    mix = dict(local=local, share=w[:, 2])
                guess, _ = memories[key].score(
                    rows, z[rows], delta[rows], rho[fold], width[fold], specialist, **mix
                )
                return guess

            pred = agent.predict(z, advise)
            loss = -np.log(pred[np.arange(size), y])
            correct = pred.argmax(axis=1) == y
            for j, mask in enumerate(masks):
                sums[key][j] += (loss[mask].sum(), correct[mask].sum(), charged[mask].sum())
            agent.observe(known)
    record = dict(n=int((order >= 0).sum()), sessions=len(order))
    for key, amount in sums.items():
        if amount[:, 2].sum() != cost[key] or cost[key] != memories[key].count.sum():
            raise ValueError("Mismatched charges")
        record[key] = [[float(x), int(y), int(v)] for x, y, v in amount]
    return record


def direct(data, maps):
    """No label updates. Use the correct key, one primary head and a fresh 32-query session."""
    rng = np.random.default_rng(NATIVE_SEED)
    totals = []
    for k, prior in enumerate(maps):
        idx = rng.permutation(np.flatnonzero(data.key == k))
        seq = np.pad(idx, (0, (-len(idx)) % 32), constant_values=-1).reshape(-1, 32)
        agents = {n: Memory(len(seq), data.z.shape[1], n) for n in Memory.METHODS}
        sums = {n: np.zeros(3, dtype=int) for n in (*Memory.METHODS, "shared")}
        billed = {n: 0 for n in agents}
        for part in seq.T:
            active = np.flatnonzero(part >= 0)
            if not len(active):
                continue
            source = part[active]
            z = data.z[source]
            delta = prior.predict(z)
            rho = np.full(len(z), prior.rho)
            width = np.full(len(z), prior.width)
            winner = {}
            actual = {}
            for key, agent in agents.items():

                def fetch(rows):
                    billed[key] += len(rows)
                    return data.advice(part[rows], np.full(len(rows), k, dtype=int))

                pred, calls = agent.score(active, z, delta, rho, width, fetch)
                winner[key] = pred.argmax(1)
                actual[key] = len(calls)
            winner["shared"] = z.argmax(1)
            actual["shared"] = 0
            # Only now consult the observed class.
            for name, values in winner.items():
                sums[name] += (
                    np.sum(values == data.y[source]),
                    np.sum(values != winner["live"]),
                    actual[name],
                )
        if any(billed[n] != m.count.sum() or billed[n] != sums[n][2] for n, m in agents.items()):
            raise ValueError("Mismatched key calls")
        totals.append(
            dict(n=len(idx), sessions=len(seq), **{k: v.tolist() for k, v in sums.items()})
        )
    return totals
