"""Freeze four forecasts for a tick, then reveal exactly four labels."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from articles import features
from hive.live_check import merged
from . import memory as mem, outcome

WIDTH = 3
PAUSE = 12


def inputs(rt, vocab, blocks):
    """Identical examples with and without the previous segments in attention."""
    groups = len(blocks)
    if tuple(blocks.shape[1:]) != (4, 4, 128):
        raise ValueError("Expected four lanes of four segments")
    ids = torch.as_tensor(blocks, device=rt.dev, dtype=torch.long)
    split = ids.view(groups * 4, 4, 128)
    short, long = features.capture(rt, split, vocab, paired=True)
    rt.pace()
    # Each read-only retrieval query is the visible 32-token prefix.
    _, q = features.extract(rt.core, split[:, 1:, :32].reshape(-1, 32))
    visible = F.normalize(q, dim=-1).mean(1).view(groups, 4, 3, -1)
    axis = F.normalize(short.inputs[:, 0], dim=-1).mean(1).view(groups, 4, -1)
    sim = F.normalize(visible, dim=-1) @ F.normalize(axis[:, None], dim=-1).transpose(-2, -1)
    read = sim.argmax(-1)

    def both(a, b):
        return torch.cat((a, b)).view(groups * 2, 4, 384, -1)

    return (
        both(short.inputs, long.inputs),
        both(short.residual, long.residual),
        both(short.target, long.target).squeeze(-1),
        read.repeat(2, 1, 1),
        ids,
    )


def check_weight(rt, ids, banks, pred, step, vocab):
    """Install the actual matrices on the first lane and recompute from tokens."""
    trace = []
    current = 1 + step // 96
    prefix = 32 + step % 96
    for b in (0, len(ids)):
        seq = (
            ids[0, 0, current, :prefix] if b == 0 else ids[0, 0].flatten()[: 128 * current + prefix]
        )
        for method, update in enumerate((banks[0].dense(b), banks[1].dense(b, 0)), 1):
            with merged(rt.weight, update):
                r, _ = features.extract(rt.core, seq[None], keys=False)
                logits = features.normalize(r[0, -1], vocab.eps) @ vocab.table.T
                reference = pred.log_probs[method, b, 0]
                diff = float((r[0, -1] - pred.raw[method, b, 0]).abs().max())
                gap = float((logits.log_softmax(-1) - reference).abs().max())
                trace.append(
                    [step, b != 0, method, diff, gap, bool(logits.argmax() == reference.argmax())]
                )
        rt.restored()
    return trace


def warm(z, r, tok, vocab):
    zz = z[:, :, :96]
    rr = r[:, :, :96]
    yy = tok[:, :, :96]
    # Only the last WINDOW warm observations supply updates and cache values.
    first = 96 - mem.WINDOW
    g = torch.zeros_like(rr)
    g[:, :, first:] = features.gradient(
        rr[:, :, first:].flatten(0, 2), vocab.table, vocab.eps, yy[:, :, first:].flatten()
    ).view_as(g[:, :, first:])
    return mem.History.seed(zz, rr, yy, g)


def new_stats(count, device):
    return dict(
        table=torch.zeros((count, len(outcome.METHODS), 4), device=device, dtype=torch.float64),
        actions=torch.zeros((count, 4, 3), device=device, dtype=torch.int64),
        posterior=torch.zeros((count, 4, 3), device=device, dtype=torch.float64),
    )


def tick(banks, initial, h, z, r, target, logmass, route, vocab, stats, *, probe=None):
    pred = mem.predict(banks, initial, h, z, r, logmass, vocab)
    if probe is not None:
        probe(pred)
    # route fixed by the anonymous prefix, memory ownership known at feedback.
    index = (route - torch.arange(4, device=z.device)[None]) % 4
    selected = torch.where(index == 0, 2, index + 4).unsqueeze(0)
    actions = pred.leader[..., None] == torch.arange(3, device=z.device)
    # Feedback barrier. No current targets used by the model or selector above.
    score, correct, grad = pred.observe(target, vocab)
    totals = []
    for mat in (score, correct):
        totals.append(torch.cat([mat, mat.gather(0, selected)], dim=0))
    loss, hits = totals
    stats["table"] += torch.stack(
        (
            -loss.double().sum(-1),
            hits.sum(-1),
            (hits & ~hits[:1]).sum(-1),
            (~hits & hits[:1]).sum(-1),
        ),
        dim=-1,
    ).transpose(0, 1)
    stats["actions"] += actions
    stats["posterior"] += pred.posterior.permute(1, 2, 0)
    logmass += score[:3].double()
    h.advance(z, r, target, grad)


@torch.inference_mode()
def measure(rt, vocab, blocks):
    z, r, targets, route, ids = inputs(rt, vocab, blocks)
    n = len(z)
    h = warm(z, r, targets, vocab)
    initial = h.banks()[1]
    mass = torch.zeros((3, n, 4), device=z.device, dtype=torch.float64)
    stats = new_stats(n, z.device)
    checks = []
    for i in range(288):
        if i % PAUSE == 0:
            rt.pace()
        banks = h.banks()
        probe = None
        if i in (0, 143, 287):

            def probe(pred):
                checks.extend(check_weight(rt, ids, banks, pred, i, vocab))

        j = i + 96
        tick(
            banks,
            initial,
            h,
            z[:, :, j],
            r[:, :, j],
            targets[:, :, j],
            mass,
            route[:, :, i // 96],
            vocab,
            stats,
            probe=probe,
        )
    if not torch.isfinite(stats["table"]).all() or not torch.isfinite(mass).all():
        raise ArithmeticError("Non-finite observations")
    record = []
    for i in range(n):
        a = stats["table"][i].tolist()
        row = [[x, *map(int, counts)] for x, *counts in a]
        record.append(
            dict(
                metrics=dict(zip(outcome.METHODS, row, strict=True)),
                route=route[i].tolist(),
                posterior=stats["posterior"][i].tolist(),
                actions=stats["actions"][i].tolist(),
                losses=(-mass[:, i].T).tolist(),
            )
        )
    return dict(rows=record, checks=checks)
