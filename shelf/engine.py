"""Four gradient updates from one checkpoint. Score where each update could live."""

from __future__ import annotations

import numpy as np
import torch

from articles import adapt, features
from blind import engine as one, signals
from . import place, policy, text

STEP = 0.003


def split(group, rng):
    """Never expose source IDs (or the unused blocks of new manuals) to a policy."""
    if group.shape != (6, 4, 128) or group.dtype != np.int64 or group.min() < 0:
        raise ValueError("Expected six manuals of four 128-token blocks")
    sequence = rng.permutation(12)
    queries = group[:, 2:].reshape(12, 128)[sequence].copy()
    truth = np.repeat([1, 2, 4, 8, 0, 0], 2)[sequence]
    return group[:4, :2].copy(), queries, truth


def _matrix(things):
    return np.array(things, dtype=np.int64, order="C", copy=True)


def _take(engine, tokens):
    n = len(tokens)
    if tokens.shape != (n, 128) or n not in (4, 8, 12):
        raise ValueError("Expected 4, 8 or 12 blocks")
    ids = torch.as_tensor(_matrix(tokens), device=engine.dev)
    # Match the short-context forward in the text controls, down to batch size.
    parts = [features.extract(engine.core, batch) for batch in ids.split(4)]
    return ids, torch.cat([r for r, _ in parts]), torch.cat([z for _, z in parts])


@torch.inference_mode()
def learn(engine, vocab, support):
    """Train just the projection on observed transitions, reset attention between blocks."""
    if support.shape not in ((4, 1, 128), (4, 2, 128)):
        raise ValueError("Expected four sources with one or two blocks each")
    ids, r, z = _take(engine, support.reshape(-1, 128))
    y = vocab.indices(ids[:, one.VISIBLE :]).reshape(4, -1)
    count = 96 * support.shape[1]
    rows = r[:, one.TAIL].reshape(4, count, -1).contiguous()
    x = z[:, one.TAIL].reshape(4, count, -1).contiguous()
    g = features.gradients(features.Features(rows, x, y, rows), vocab)
    update = adapt.memory(x, rows, g, "center")
    if not torch.isfinite(update.value).all() or not torch.isfinite(update.key).all():
        raise ArithmeticError("Nonfinite update")
    # The historical one-tool summary takes exactly 256 tokens. Repeating the
    # first block at validation leaves whole-history cosines unchanged.
    profile = []
    for ids_i, r_i in zip(support, r.reshape(4, -1, r.shape[-1]).cpu().numpy(), strict=True):
        repeat = 2 // support.shape[1]
        profile.append(signals.prepare(np.tile(ids_i.ravel(), repeat), np.tile(r_i, (repeat, 1))))
    engine.pace()
    return update, profile


@torch.inference_mode()
def inspect_prefix(engine, prefixes, profiles):
    """Reuse the frozen one-specialist features on a detached prefix per manual."""
    if prefixes.shape not in ((4, 32), (12, 32)) or len(profiles) != 4:
        raise ValueError("Only four profiles and 32 visible positions are allowed")
    ids = torch.as_tensor(_matrix(prefixes), device=engine.dev)
    r, z = features.extract(engine.core, ids)
    sims = np.asarray(
        [
            [signals.extract(profile, p, hidden)[:2] for profile in profiles]
            for p, hidden in zip(prefixes, r.cpu().numpy(), strict=True)
        ]
    )
    return sims[:, :, 1].copy(), sims[:, :, 0].copy(), (ids, r, z)


def _subsets(r, z, update):
    proposal = update.proposals(z)
    for mask in range(16):
        if not mask:
            yield r
            continue
        indexes = [i for i in range(4) if mask & (1 << i)]
        yield r + STEP * proposal[:, indexes].sum(dim=1)


@torch.inference_mode()
def preview(engine, vocab, prefix_features, update):
    """Per-request diagnostic. Choose a temporary subset on the first 31 transitions."""
    ids, r, z = prefix_features
    if ids.shape != (12, 32) or r.shape[:2] != ids.shape or z.shape[:2] != ids.shape:
        raise ValueError("The preview cannot see a scored target")
    y = vocab.indices(ids[:, 1:])
    costs = []
    for mask, out in enumerate(_subsets(r[:, :-1], z[:, :-1], update)):
        costs.append(adapt.measures(out, y, vocab)[0].sum(dim=1).cpu().numpy())
        if mask % 4 == 3:
            engine.pace()
    table = np.array(costs).T
    # Same tie rule as the placement search.
    return np.array(
        [min(range(16), key=lambda k: (float(row[k]), k.bit_count(), k)) for row in table]
    )


@torch.inference_mode()
def table(engine, vocab, blocks, update):
    """Each cell has sum loss, correct, repaired, spoiled relative to no change."""
    ids, r, z = _take(engine, blocks)
    y = vocab.indices(ids[:, one.VISIBLE :])
    preds = {}
    for mask, out in enumerate(_subsets(r[:, one.TAIL], z[:, one.TAIL], update)):
        preds["leave" if mask == 0 else mask] = adapt.measures(out, y, vocab)
        if len(y) == 12 or mask % 3 == 2:
            engine.pace()
    values = one.metrics(preds, y)
    return np.stack([values["leave"]] + [values[i] for i in range(1, 16)], axis=1)


@torch.inference_mode()
def hybrid(engine, vocab, support, queries, bits, update):
    """When the text selector calls a manual, test its correction in that context too."""
    summaries = []
    for start in range(0, 12, 4):
        branch = bits[start : start + 4]
        ids = one.tokens(queries[start : start + 4], engine.dev, 128)
        y = vocab.indices(ids[:, one.VISIBLE :])
        base, _ = features.extract(engine.core, ids, keys=False)
        pred = adapt.measures(base[:, one.TAIL], y, vocab)
        # Compute rows with and without extra history separately to avoid padding.
        loss, top = [x.clone() for x in pred]
        rows = np.flatnonzero(branch)
        if len(rows):
            keys = np.array([int(branch[j]).bit_length() - 1 for j in rows])
            history = one.tokens(support[keys].reshape(-1, 256), engine.dev, 256)
            selected = torch.as_tensor(rows, device=engine.dev, dtype=torch.long)
            packed = torch.cat([history, ids[selected]], dim=1)
            r, z = features.extract(engine.core, packed)
            sl = slice(-97, -1)
            delta = update.proposals(z[:, sl])
            expert = torch.as_tensor(keys, device=engine.dev, dtype=torch.long)
            corrected = r[:, sl] + STEP * delta[torch.arange(len(keys), device=engine.dev), expert]
            loss[selected], top[selected] = adapt.measures(corrected, y[selected], vocab)
        summaries.append(one.metrics(dict(leave=pred, hybrid=(loss, top)), y)["hybrid"])
        engine.pace()
    return np.concatenate(summaries)


def public_table(stats):
    if stats.shape[-1] != 4 or not np.isfinite(stats).all():
        raise ArithmeticError("Nonfinite or misaligned statistics")
    if stats.ndim > 1:
        return [public_table(x) for x in stats]
    return [float(stats[0]), *(int(x) for x in stats[1:])]


@torch.inference_mode()
def experiment(engine, vocab, group, seed, model, check_live=False):
    """Select the installation before refitting. Score evaluation queries only afterward."""
    if model["weights"]["chosen"] != "activation":
        raise ValueError("Expected frozen activation rule")
    cutoff = float(model["weights"]["thresholds"]["activation"])
    support, queries, truth = split(group, np.random.default_rng(seed))
    small, history = learn(engine, vocab, support[:, :1])
    calibration = support[:, 1].copy()
    sim, _, _ = inspect_prefix(engine, calibration[:, :32].copy(), history)
    val = table(engine, vocab, calibration, small)[:, :, 0] / 96
    plan = place.validation(val, sim, cutoff)
    del small, history
    update, history = learn(engine, vocab, support)
    activation, lexical, states = inspect_prefix(engine, queries[:, :32].copy(), history)
    route = place.routes(activation, cutoff)
    nearest = place.routes(activation, -1)
    lex = place.routes(lexical, 0)
    temporary = preview(engine, vocab, states, update)
    del states
    context = text.alternatives(engine, vocab, support, queries, route, lex, model["text"])
    # The feedback policy is a full-information replay. Every action comes
    # from the frozen scores or rows strictly earlier in the stream.
    results = table(engine, vocab, queries, update)
    choices = policy.run(plan["scores"], route, results)
    if not (
        np.all(choices["chosen"] == plan["chosen"]) and np.all(choices["simple"] == plan["simple"])
    ):
        raise ArithmeticError("Frozen placements differ from replay")
    extra = hybrid(engine, vocab, support, queries, context["preview"], update)
    if not np.array_equal(results[:, 0, 1:], context["metrics"][:, 0, 1:]):
        raise ValueError("Batching changed the baseline winner counts")
    physically = None
    if check_live:
        from . import live

        physically = live.check(engine, vocab, update, queries, plan["chosen"], route, STEP)
    if engine.restored() is not True:
        raise RuntimeError("Model was not restored")
    return dict(
        validation=dict(loss=val.tolist(), similarity=sim.tolist(), plan=plan),
        owner=truth.tolist(),
        routed=route.tolist(),
        nearest=nearest.tolist(),
        lexical=lex.tolist(),
        temporary=temporary.tolist(),
        preview=context["preview"].tolist(),
        decisions={name: path.tolist() for name, path in choices.items()},
        weights=public_table(results),
        text=public_table(context["metrics"]),
        hybrid=public_table(extra),
        live=physically,
        delta_bytes=sum(x.numel() * x.element_size() for x in (update.value, update.key)),
    )
