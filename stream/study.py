"""Anonymous streams, independent controls, and scoring after each commitment."""
from itertools import product
from time import perf_counter
from typing import NamedTuple

from model import Bank, DIM, SLOTS, F, candidates, torch


class Visit(NamedTuple):
    support: torch.Tensor  # twelve observed products y*x per world
    query: torch.Tensor
    answers: torch.Tensor
    identity: torch.Tensor  # evaluator and explicitly privileged reference only


def world(rng, batch, rounds, queries, probes=False):
    """No input feature identifies the hidden function. Only feedback differs."""
    rows = torch.arange(batch)
    rules = F.normalize(torch.randn(batch, 6, DIM, generator=rng), dim=-1)
    old, new = rules[:, 2:4], rules[:, 4:]
    rules[:, 4:] = F.normalize(new - (new * old).sum(-1, keepdim=True) * old, dim=-1)

    def sample(ids):
        x = torch.randn(batch, 12 + queries, DIM, generator=rng)
        y = torch.where((x * rules[rows, ids, None]).sum(-1) >= 0, 1., -1.)
        flip = torch.rand(batch, 12, generator=rng) < 0.05
        feedback = torch.where(flip, -y[:, :12], y[:, :12])
        return Visit(x[:, :12] * feedback[:, :, None], x[:, 12:], y[:, 12:], ids)

    visits = []
    for r in range(1, rounds + 1):
        order = torch.rand(batch, 4, generator=rng).argsort(dim=1)
        if 6 <= r <= 8:
            order = torch.where(order >= 2, order + 2, order)
        visits.extend(sample(ids) for ids in order.unbind(1))
    held = [sample(torch.full((batch,), i)) for i in (2, 3)] if probes else []
    return visits, held


def competition(mode, support, bank, editor, params, *, commit=True, privileged_id=None):
    """Choose weights from calibration alone, except in the named ID reference."""
    rows = bank.rows
    zero = torch.zeros_like(rows)
    prototype = support.mean(1)
    if mode == "frozen":
        return torch.zeros_like(prototype), None, None
    if mode == "mean":
        return prototype, None, None
    if mode == "ridge":
        # X'X is unchanged by multiplying every row by its observed sign.
        gram = support.transpose(1, 2) @ support
        w = torch.linalg.solve(gram + params["ridge"] * torch.eye(DIM), support.sum(1))
        return w, None, None
    if mode == "retrieve":
        threshold, strength = params["retrieve"]
        similarity = F.cosine_similarity(bank.heads[:, :SLOTS], prototype[:, None], dim=-1)
        value, index = similarity.masked_fill(bank.last < 0, -torch.inf).max(1)
        w = prototype + strength * (value > threshold)[:, None] * bank.heads[rows, index]
        if commit:
            bank.write(zero + SLOTS, prototype)  # FIFO, never edit a retrieved item
        return w, None, None
    if mode in ("single_fixed", "single_learned", "known_id"):
        index = privileged_id if mode == "known_id" else zero
        fixed = params["single_fixed"] if mode == "single_fixed" else None
        current = bank.heads[rows, index][:, None, :]
        updates, _, _ = candidates(current, support, None if fixed else editor, fixed)
        w = updates[:, 0]
        if commit:
            bank.write(index, w)
        return w, None, None

    router, updater = mode.split("_")
    k, keep, step = params["hand_fixed"]
    updates, choice, scores = bank.propose(
        support, None if mode == "hand_fixed" else editor,
        fixed=(keep, step) if updater == "fixed" else None,
        threshold=k if router == "hand" else None)
    w = updates[rows, choice]
    other = None
    if mode == "learned_learned" and bank.tick > 0:
        alternate = scores.scatter(1, choice[:, None], -torch.inf).argmax(1)
        other = updates[rows, alternate]
    event = bank.write(choice, w) if commit else None
    return w, other, event


def predict(w, query):
    return (query * w[:, None, :]).sum(-1) >= 0


def accuracy(pred, answers):
    return (pred == (answers > 0)).float().mean(-1)


def select_controls(validation):
    """Grid search only on the sixteen recurring visits of separate worlds."""
    rates = tuple(product((0.5, 0.85, 1.), (1., 3., 6., 9.)))
    grids = {
        "ridge": (0.1, 1., 10., 100.),
        "retrieve": product((0.4, 0.6, 0.8), (0.5, 1., 2.)),
        "single_fixed": rates,
        "hand_fixed": ((k, a, h) for k in range(7, 14) for a, h in rates),
    }

    def objective(mode, setting):
        bank = Bank(len(validation[0].support))
        score = 0
        for i, v in enumerate(validation):
            w, _, _ = competition(mode, v.support, bank, None, {mode: setting})
            if i >= 4:
                score += accuracy(predict(w, v.query), v.answers).sum().item()
        return score

    return {mode: max(grid, key=lambda p: objective(mode, p)) for mode, grid in grids.items()}


def summarize(values, ids, probes):
    """Visit/world accuracies. Mask shifted and returning rules only after inference."""
    def pct(tensor):
        return round(tensor.nanmean().item() * 100, 5)

    return {
        "first": pct(values[:4]),
        "repeat": pct(values[4:20]),
        "shift_new": pct(values[20:24][ids[20:24] >= 4]),
        "shift_repeat": pct(values[24:32][ids[24:32] >= 4]),
        "return": pct(values[32:36][ids[32:36] >= 2]),
        "overall": pct(values),
        "probe_before": pct(probes[0]),
        "probe_after": pct(probes[1]),
        "forget_pp": pct(probes[0] - probes[1]),
    }


def evaluate(mode, editor, params, visits, held, audit=None):
    """Run once, score next queries, and keep probes and runner-up read-only."""
    batch = len(visits[0].support)
    bank = Bank(batch)
    primary, alternate, probes, other_probes = [], [], [], []
    events = []
    elapsed = 0.
    for i, v in enumerate(visits):
        before = perf_counter()
        weights, other, event = competition(
            mode, v.support, bank, editor, params,
            privileged_id=v.identity if mode == "known_id" else None)
        pred = predict(weights, v.query)
        elapsed += perf_counter() - before
        primary.append(accuracy(pred, v.answers))
        if mode == "learned_learned":
            alternate.append(accuracy(predict(other, v.query), v.answers) if other is not None
                             else torch.full((batch,), torch.nan))
        if event is not None:
            slot, fresh, evict = event
            events.append(torch.stack([fresh, ~fresh, evict]))
            if audit is not None:
                audit.append({"visit": i + 1, "slot": slot[0].item(), "fresh": fresh[0].item(),
                              "evicted": evict[0].item(), "written_weights": weights[0].tolist()})
        if i + 1 in (20, 32):
            readings, alternatives = [], []
            for p in held:
                head, runner, _ = competition(
                    mode, p.support, bank, editor, params, commit=False,
                    privileged_id=p.identity if mode == "known_id" else None)
                readings.append(accuracy(predict(head, p.query), p.answers))
                if runner is not None:
                    alternatives.append(accuracy(predict(runner, p.query), p.answers))
            probes.append(torch.stack(readings))
            if alternatives:
                other_probes.append(torch.stack(alternatives))

    ids = torch.stack([v.identity for v in visits])
    result = summarize(torch.stack(primary), ids, probes)
    result["us_per_visit"] = round(elapsed * 1e6 / (batch * len(visits)), 3)
    if events:
        counts = torch.stack(events).sum((0, 2)).tolist()
        result.update(dict(zip(("fresh", "reuse", "evict"), counts)))
    runner_up = summarize(torch.stack(alternate), ids, other_probes) if alternate else None
    return result, runner_up
