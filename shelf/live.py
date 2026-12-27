"""Check installed shared writes and temporary routed writes against factored edits."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch

from articles import adapt, features
from hive.live_check import merged
from . import place


_REQUESTS, _BATCH = 12, 4
_TARGETS = slice(31, 127)


def _reference(engine, ids, update, step, deltas):
    """One unchanged pass per batch. Also check every tool, even if nobody calls it."""
    raw, effects = [], []
    active = torch.zeros(place.N, device=ids.device, dtype=torch.bool)
    error = engine.weight.new_zeros(())
    for batch in ids.split(_BATCH):
        engine.pace()
        r, z = features.extract(engine.core, batch)
        z = z[:, _TARGETS].contiguous()
        proposals = update.proposals(z)
        raw.append(r[:, _TARGETS].contiguous())
        effects.append(proposals)
        for j, delta in enumerate(deltas):
            direct = z @ delta.T
            active[j] |= (direct != 0).any()
            error = torch.maximum(error, (direct - step * proposals[:, j]).abs().max())
    if not torch.isfinite(error):
        raise ArithmeticError("Nonfinite tool comparison")
    shadow = dict(effective_tools=int(active.sum()), max_abs_effect_error=float(error))
    return torch.cat(raw), torch.cat(effects), shadow


def _install(weight, deltas, mask):
    """No edit for zero or disabled. Sum selected matrices without a stacked copy."""
    if mask <= 0:
        return nullcontext()
    selected = [delta for bit, delta in zip(place.BITS, deltas, strict=True) if bit & mask]
    change = selected[0]
    if len(selected) > 1:
        change = change.clone()
        for other in selected[1:]:
            change.add_(other)
    return merged(weight, change)


def _physical(engine, ids, deltas, mask, routes, base):
    """Keep the shared projection installed. Group equal local calls for execution."""
    hidden = torch.empty_like(base)
    # Construct the physical calls independently of the reference subset logic.
    local = np.zeros_like(routes) if mask < 0 else routes & ~mask
    forwards = 0
    try:
        with _install(engine.weight, deltas, mask):
            for bit in (0, *place.BITS):
                rows = np.flatnonzero(local == bit)
                if not len(rows):
                    continue
                with _install(engine.weight, deltas, bit):
                    if not torch.isfinite(engine.weight).all():
                        raise ArithmeticError("Invalid installed projection")
                    for index in torch.as_tensor(rows, device=ids.device).split(_BATCH):
                        if forwards % _BATCH == 0:
                            engine.pace()
                        out = engine.core(input_ids=ids.index_select(0, index), use_cache=False)
                        hidden.index_copy_(0, index, out.last_hidden_state[:, _TARGETS])
                        forwards += 1
    finally:
        if not engine.restored():
            raise RuntimeError("Failed to restore original projection")
    return hidden, int(np.count_nonzero(local))


def _actual(engine, vocab, hidden, target):
    """Use the model's normalized outputs and real head, excluding padded rows."""
    logits = engine.model.lm_head(hidden).index_select(1, vocab.ids)
    logp = torch.log_softmax(logits, dim=1)
    return -logp.gather(1, target[:, None]).flatten().double(), logp.argmax(1)


def _compare(engine, vocab, target, hidden, base, effects, mask, routes, step, calls):
    subsets = place.effective(mask, routes)
    if calls != int(place.true_calls(mask, routes).sum()):
        raise ArithmeticError("Inconsistent specialist call count")
    include = (subsets[:, None] & np.asarray(place.BITS)) != 0
    use = torch.as_tensor(include, device=effects.device)
    expected = base + step * (effects * use[:, :, None, None]).sum(1)
    differences, errors, losses, correct = [], [], [], []
    for start in range(0, _REQUESTS, _BATCH):
        engine.pace()
        sl = slice(start, start + _BATCH)
        loss, top = adapt.measures(expected[sl], target[sl], vocab, max_tokens=96)
        for h, y, old, winner in zip(hidden[sl], target[sl], loss, top, strict=True):
            live_loss, live_top = _actual(engine, vocab, h, y)
            differences.append((live_top != winner).sum())
            errors.append((live_loss - old).abs().max())
            losses.append(live_loss.sum())
            correct.append((live_top == y).sum())
    maximum = torch.stack(errors).max()
    total = torch.stack(losses).sum()
    if not torch.isfinite(maximum) or not torch.isfinite(total):
        raise ArithmeticError("Nonfinite physical prediction")
    if not engine.restored():
        raise RuntimeError("Unexpected projection after readout")
    return dict(
        mask=mask,
        targets=target.numel(),
        calls=calls,
        nll_sum=float(total),
        correct=int(torch.stack(correct).sum()),
        winner_disagreements=int(torch.stack(differences).sum()),
        max_abs_loss=float(maximum),
        restored=True,
    )


@torch.inference_mode()
def check(engine, vocab, update, queries, mask, routing, step):
    """Verify 12 requests in chosen, all-written and routed-only configurations.

    Requests sharing a temporary write can run together. Count one specialist
    call per assisted request. Reuse identical configurations if the chosen
    mask equals a control. No individual input or forecast leaves this check.
    """
    mask = place._integer(mask, -1, place.FULL)
    routes = place._bits(routing)
    scale = np.asarray(step)
    if (
        routes.shape != (_REQUESTS,)
        or not isinstance(queries, np.ndarray)
        or queries.shape != (_REQUESTS, 128)
        or queries.dtype != np.int64
        or queries.min() < 0
        or scale.shape != ()
        or scale.dtype.kind not in "fiu"
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("Invalid requests, routes or strength")
    if not engine.restored():
        raise RuntimeError("Expected original projection at entry")
    step = float(scale)
    ids = torch.as_tensor(queries.copy(), device=engine.dev)
    targets = vocab.indices(ids[:, 32:])
    deltas = update.dense(step)
    if (
        deltas.shape != (place.N, *engine.weight.shape)
        or deltas.device != engine.weight.device
        or deltas.dtype != engine.weight.dtype
        or not torch.isfinite(deltas).all()
    ):
        raise ValueError("Expected four finite changes to the last projection")

    base, effects, shadow = _reference(engine, ids, update, step, deltas)
    results = {}
    for m in dict.fromkeys((mask, place.FULL, 0)):
        hidden, calls = _physical(engine, ids, deltas, m, routes, base)
        results[m] = _compare(engine, vocab, targets, hidden, base, effects, m, routes, step, calls)
    return dict(chosen=results[mask].copy(), write=results[place.FULL], tools=results[0] | shadow)
