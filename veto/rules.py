"""How much probability to give each route before the next observation."""

from __future__ import annotations

import torch
from torch.nn.functional import one_hot
from shelf.study import RULES

THRESHOLD = RULES["text"]["thresholds"]["probe"]
CERTAINTY = 0.99
WIDTH = 7
WARM = 31
TARGETS = 96


def _history(index, prototype):
    return one_hot(index, WIDTH).to(prototype.dtype)


def _inputs(cost, near):
    if (
        cost.ndim != 3
        or cost.shape[1:] != (WARM, WIDTH)
        or cost.shape[0] == 0
        or not torch.isfinite(cost).all()
        or (cost < 0).any()
    ):
        raise ValueError("Only the 31 revealed transitions can select the candidate")
    if near.dtype != torch.long or near.shape != (len(cost),) or near.min() < 0 or near.max() > 3:
        raise ValueError("Supply one activation-nearest index per request")


def select(cost, near):
    """All initial decisions depend solely on the visible transitions."""
    _inputs(cost, near)
    score = cost.double().sum(1)
    gains = (score[:, :1] - score[:, 3:]) / WARM
    gains_near = gains.gather(1, near[:, None]).squeeze(1)
    best = gains.argmax(-1)
    yes = gains.max(-1).values >= THRESHOLD
    good = gains_near >= THRESHOLD
    fixed = {k: torch.full_like(best, i) for i, k in enumerate(("leave", "write", "call"))}
    fixed.update(forced=near + 3, accept=best + 3)
    for suffix, which in (("", 0), ("_write", 1), ("_call", 2)):
        fixed["preview" + suffix] = torch.where(yes, best + 3, which)
        fixed["check" + suffix] = torch.where(good, near + 3, which)
    return dict(nearest=near + 3, best=best + 3, gains=gains, prefix=score, fixed=fixed)


def _pair(cost, index, other):
    # A base route has twice the prior mass of one of the four histories.
    text = cost.gather(-1, index[:, None, None].expand(-1, cost.shape[1], 1))
    logratio = cost[:, :, other : other + 1] - text
    mass = torch.sigmoid(logratio - 0.6931471805599453)
    choice = _history(index, cost)[:, None, :]
    base = _history(torch.full_like(index, other), cost)[:, None, :]
    return mass * choice + (1 - mass) * base


def _all(cost, which):
    priors = cost.new_zeros(WIDTH)
    priors[3:] = 1
    if which is None:
        priors[:3] = 2 / 3
    else:
        priors[which] = 2
    return torch.softmax(priors.log() - cost, dim=-1)


def freeze_at_confidence(revisit, limit=CERTAINTY):
    """Choose one path forever at the first crossing, including that step."""
    if not 0.5 < limit <= 1:
        raise ValueError("Ambiguous or impossible stopping rule")
    n, m, k = revisit.shape
    masses, route = revisit.max(-1)
    clock = torch.arange(m, device=masses.device)[None, :]
    stop = torch.where(masses >= limit, clock, m).amin(-1)
    chosen = route.gather(1, stop.clamp(max=m - 1)[:, None])
    acts = torch.where((clock < stop[:, None]).unsqueeze(-1), revisit, one_hot(chosen, k).double())
    return acts, stop, torch.where(stop < m, chosen.squeeze(1), -1)


def policy(choice, loss):
    """loss[:, t] affects only t+1 and later. Carry no state across requests."""
    if (
        loss.ndim != 3
        or loss.shape[1:] != (TARGETS, WIDTH)
        or len(loss) != len(choice["best"])
        or not torch.isfinite(loss).all()
        or (loss < 0).any()
    ):
        raise ValueError("Expected 96 scores for each alternative")
    past = torch.zeros_like(loss, dtype=torch.float64)
    past[:, 1:] = loss[:, :-1].double().cumsum(1)
    costs = past + choice["prefix"][:, None, :]
    best = choice["best"]
    p = _pair(costs, best, 0)
    weights = dict(
        revisit=p,
        frozen=p[:, :1].expand_as(p),
        restart=_pair(past, best, 0),
        nearby=_pair(costs, choice["nearest"], 0),
        revisit_write=_pair(costs, best, 1),
        revisit_call=_pair(costs, best, 2),
        all=_all(costs, 0),
        all_write=_all(costs, 1),
        all_call=_all(costs, 2),
        all_routes=_all(costs, None),
    )
    weights["commit"], stop, chosen = freeze_at_confidence(p)
    pick = p.argmax(-1)
    if any(
        not torch.isfinite(w).all() or (w < 0).any() or (w.sum(-1) - 1).abs().max() > 1e-12
        for w in weights.values()
    ):
        raise ArithmeticError("Invalid mixture")
    return weights, pick, stop, chosen
