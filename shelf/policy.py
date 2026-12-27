"""Replay placement policies using full counterfactual losses after each request."""

from __future__ import annotations

import numpy as np

from . import place

REQUESTS = 12
TOKENS = 96
SIMPLE = (-1, 0, place.FULL)


def _pick(costs, choices=place.MASKS):
    # Use the same exact tie rule as place.validation, including -1 before 0.
    return min(choices, key=lambda m: (costs[m + 1], max(0, m).bit_count(), m))


def run(scores, routing, metric):
    """Return five length-12 int64 arrays of strategy IDs in request order.

    scores[m + 1] is the validation mean in nats per token for strategy m,
    from -1 (leave unchanged) to 15 (write all four). routing[i] is one bit
    selected by the prefix router, or zero for abstention. metric[i, t] holds
    four totals for the 96-token suffix with update subset t applied, in the
    order nats, correct, repaired, spoiled. Only the nats enter a decision.

    chosen and simple keep their validation choices. online and simple_online
    start with four validation requests' weight. reactive uses just the latest
    completed request after starting with chosen. This retrospective replay
    assumes full feedback for every subset after each request finishes.
    """
    prior = np.asarray(scores)
    routing = np.asarray(routing)
    metric = np.asarray(metric)
    if (
        prior.shape != (len(place.MASKS),)
        or prior.dtype.kind not in "fiu"
        or not np.isfinite(prior).all()
        or (prior < 0).any()
    ):
        raise ValueError("Expected 17 nonnegative finite validation losses")
    if routing.shape != (REQUESTS,):
        raise ValueError("Expected one route per request")
    if metric.shape != (REQUESTS, place.FULL + 1, 4) or metric.dtype.kind not in "fiu":
        raise ValueError("Expected a numeric (12, 16, 4) counterfactual table")

    # This map depends only on router bits. Each action uses exactly one
    # copy of a selected update even if that update is already shared.
    subsets = np.column_stack([place.effective(m, routing) for m in place.MASKS])
    prior = prior.astype(np.float64, copy=False)
    previous = prior
    cumulative = 4.0 * prior
    policies = dict(
        chosen=np.full(REQUESTS, _pick(prior), dtype=np.int64),
        simple=np.full(REQUESTS, _pick(prior, SIMPLE), dtype=np.int64),
        online=np.empty(REQUESTS, dtype=np.int64),
        simple_online=np.empty(REQUESTS, dtype=np.int64),
        reactive=np.empty(REQUESTS, dtype=np.int64),
    )
    for i in range(REQUESTS):
        policies["online"][i] = _pick(cumulative)
        policies["simple_online"][i] = _pick(cumulative, SIMPLE)
        policies["reactive"][i] = _pick(previous)

        # Reveal this row only after every strategy has committed its choice.
        loss = metric[i, :, 0]
        if not np.isfinite(loss).all() or (loss < 0).any():
            raise ValueError("Invalid counterfactual loss")
        previous = loss[subsets[i]].astype(np.float64, copy=False) / TOKENS
        cumulative += previous
        if not np.isfinite(cumulative).all():
            raise ValueError("Cumulative loss exceeded the float64 range")
    return policies
