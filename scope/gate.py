"""Predict with shared weights first and consult a local classifier only if needed."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .edits import Batch, Head, indices
from .reuse import L2, Reuse, features, linear, remap
from .selection import N_CONTEXTS, top_margin

MIXES = (0.125, 0.25, 0.375, 0.5, 0.75, 1.0)
QUANTILES = (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 1 / 3, 0.5, 0.75, 1.0)
VALUE = 100  # One additional correct answer justifies up to 100 calls in selection.


def activation(margin, threshold):
    if threshold == "never":
        return np.zeros(len(margin), dtype=bool)
    if threshold == "always":
        return np.ones(len(margin), dtype=bool)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid threshold")
    return margin <= threshold


def combine(shared, local, weight, ask):
    if not 0 <= weight <= 1 or ask.dtype != bool or ask.shape != (len(shared),):
        raise ValueError("Invalid request mask or mixing weight")
    if local.shape != (int(ask.sum()), shared.shape[1]):
        raise ValueError("Unexpected specialist output count")
    out = shared.copy()
    out[ask] += weight * (local - out[ask])
    return out


def ask_tools(toolset, feat, source, mask):
    """Run heads on selected rows only. The primary policy never sees uncalled scores."""
    source = indices(source, len(toolset))
    if len(source) != len(feat) or mask.shape != source.shape or mask.dtype != bool:
        raise ValueError("Feature and gate dimensions differ")
    n = toolset[0].w.shape[1]
    selected = np.zeros((int(mask.sum()), n))
    if len(selected):
        for k in np.unique(source[mask]):
            use = source[mask] == k
            selected[use] = toolset[k](feat[mask & (source == k)])
    return selected


@dataclass(frozen=True)
class Hybrid:
    system: Reuse
    tools: tuple[Head, ...]

    @classmethod
    def fit(cls, base, recent, penalty=L2):
        m = Reuse.fit(base, recent, penalty)
        labels = np.vstack([base.y, remap(recent, m.switch.local)])
        full = Batch.join(base, recent)
        x = features(full)
        layers = tuple(
            linear(x[full.group == k], labels[full.group == k], penalty) for k in range(N_CONTEXTS)
        )
        return cls(m, layers)

    def predict(self, batch, rule):
        """No targets used. Return dispatch, specialist calls, table exceptions and semantic ID."""
        x = features(batch)
        shared = self.system.model(x)
        calls = activation(top_margin(shared), rule["threshold"])
        extra = ask_tools(self.tools, x, batch.group, calls)
        semantic = combine(shared, extra, rule["mix"], calls).argmax(1)
        decisions, exceptions = self.system.switch.call(semantic, batch.group)
        return decisions, calls, exceptions, semantic

    def compiled(self, coords):
        """Provide exactly the same optional tools after the permanent weight change.

        The shared down_proj already changed the residual. Subtract its
        contribution from each specialist's z term once, before deployment.
        Each resulting specialist is one small linear layer on (edited x, z).
        """
        head, change = self.system.compiled(coords)
        split = len(coords.scale)
        raw = head.w / coords.scale[:, None]
        lift = np.linalg.pinv(raw, rcond=1e-10)
        t = self.system.model.w[split:] / np.sqrt(2)
        tools = []
        for h in self.tools:
            correction = t @ (lift @ (h.w[:split] / coords.scale[:, None]))
            tools.append(Head(np.vstack([h.w[:split], h.w[split:] - correction]), h.bias))
        return head, change, tuple(tools)


def tune_policy(model, sample):
    """Use prior labeled examples only. For each threshold use a pre-call logit gap."""
    x = features(sample)
    n = len(sample)
    shared = model.system.model(x)
    local = ask_tools(model.tools, x, sample.group, np.ones(n, dtype=bool))
    margin = top_margin(shared)
    records = []
    for q in QUANTILES:
        threshold = {0: "never", 1: "always"}.get(q, float(np.quantile(margin, q)))
        ask = activation(margin, threshold)
        for mix in MIXES if q > 0 else (0.0,):
            mixed = combine(shared, local[ask], mix, ask)
            dest, lookups = model.system.switch.call(mixed.argmax(1), sample.group)
            correct = int((dest == sample.y.argmax(1)).sum())
            records.append(
                dict(
                    quantile=q,
                    threshold=threshold,
                    mix=mix,
                    correct=correct,
                    calls=int(ask.sum()),
                    exceptions=int(lookups.sum()),
                )
            )
    choice = max(records, key=lambda a: (a["correct"] * VALUE - a["calls"], -a["calls"]))
    full = max((r for r in records if r["threshold"] == "always"), key=lambda a: a["correct"])
    return dict(selected=choice, always=full, grid=records)


def matched(ask, groups, seed=497):
    """Random within-locale control, with exactly the observed number of full calls."""
    rng = np.random.default_rng(seed)
    out = ask.copy()
    for k in np.unique(groups):
        flag = groups == k
        out[flag] = rng.permutation(ask[flag])
    return out


def compare(model, sample, plan):
    """Additional fits are evaluation controls. They never feed the live router."""
    main, ask, lookup, semantic = model.predict(sample, plan["selected"])
    pred, permanent_lookup = model.system.predict(sample)
    x = features(sample)
    source = sample.group
    shared = model.system.model(x)
    full = np.ones(len(x), dtype=bool)
    all_local = ask_tools(model.tools, x, source, full)
    switch = model.system.switch
    pred["adaptive"] = main
    pred["adaptive_permanent"] = switch.default[semantic]
    pred["semantic_after"] = semantic
    pred["wrong_region"] = switch.call(semantic, (source + 1) % N_CONTEXTS)[0]
    mask = matched(ask, source)
    for name, ratio, use in (
        ("always_blend", plan["always"]["mix"], full),
        ("always_same", plan["selected"]["mix"], full),
        ("matched_calls", plan["selected"]["mix"], mask),
        ("specialist", 1.0, full),
    ):
        keys = combine(shared, all_local[use], ratio, use).argmax(1)
        pred[name] = switch.call(keys, source)[0]
    if not np.array_equal(
        main, switch.full(combine(shared, all_local[ask], plan["selected"]["mix"], ask), source)
    ):
        raise RuntimeError("Index adapter differs from full linear action layer")
    trace = dict(
        ask=ask,
        random_call=mask,
        exception=lookup,
        lookup=permanent_lookup,
        margin=top_margin(shared),
        first=pred["semantic"],
        last=semantic,
    )
    return pred, trace
