"""Learn how 28 temporary biases should respond to one new observation.

No weights identifying a reader or language model checkpoint are produced.
The differentiable training loop is used only on the historical partitions.
"""

from __future__ import annotations

import json

import numpy as np

from handoff import engine
from handoff.examples import PRIOR
from handoff.policy import softmax
from perspective import model, refit_fit

RATES = ("scalar", "diagonal", "dense")
CHECKPOINTS = (0, 1, 4, 8, 16, 32, 64)
SEED = 90611
LR = 0.03


def training_set():
    old, _, parts = refit_fit.original(("fit", "feedback"))
    if old["dimensions"] != dict(classes=28, readers=67):
        raise ValueError("Data dimensions")
    history = model.join(*(model.ratings(parts[stage], 67, 28) for stage in ("fit", "feedback")))
    scores, _ = refit_fit.read_history(history.votes.shape)
    if len(history) != 112449 or json.loads((PRIOR / "lock.json").read_bytes())[
        "history"
    ] != refit_fit.digest(refit_fit.HISTORY):
        raise ValueError("Historical archive")
    return scores[history.row], history.y, history.reader


def matrix(theta, style, n):
    import torch

    if style == "scalar":
        return torch.eye(n, dtype=theta.dtype, device=theta.device) * theta[0]
    if style == "diagonal":
        return torch.diag(theta)
    if style == "dense":
        return theta
    raise ValueError("Unknown update family")


def objective(x, y, order, rule):
    """Loss on each actual prediction, backpropagating through prior updates."""
    import torch

    bias = x.new_zeros((len(order), x.shape[1]))
    costs = []
    for ids in order.T:
        valid = ids >= 0
        idx = ids.clamp_min(0)
        target = y.index_select(0, idx)
        lp = (x.index_select(0, idx) + bias).log_softmax(dim=-1)
        costs.append(-(lp * target).sum(-1) * valid)
        bias = bias + ((target - lp.exp()) * valid[:, None]) @ rule
    return torch.stack(costs).sum() / (order >= 0).sum()


def fit(train, valid, initial, style, iterations=CHECKPOINTS):
    import torch
    import torch.nn.functional as F

    data, labels, owners = train
    n = data.shape[1]
    x = torch.as_tensor(data, dtype=torch.float64)
    y = F.one_hot(torch.as_tensor(labels, dtype=torch.long), n).to(torch.float64)
    z = torch.as_tensor(valid.common, dtype=torch.float64)
    target = F.one_hot(torch.as_tensor(valid.labels, dtype=torch.long), n).to(torch.float64)
    hold = torch.as_tensor(np.vstack(list(engine.orders(valid.readers, engine.CAL_SEED))))
    init = {"scalar": np.ones(1), "diagonal": np.ones(n), "dense": np.eye(n)}[style]
    theta = torch.tensor(initial * init, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([theta], lr=LR, foreach=False)
    scores = []
    models = []
    for epoch in range(max(iterations) + 1):
        if epoch:
            order = torch.as_tensor(np.vstack(list(engine.orders(owners, SEED + epoch))))
            optimizer.zero_grad()
            value = objective(x, y, order, matrix(theta, style, n))
            value.backward()
            optimizer.step()
        if epoch in iterations:
            with torch.no_grad():
                g = matrix(theta, style, n)
                score = float(objective(z, target, hold, g))
                scores.append(score)
                models.append(g.numpy().copy())
                print(f"{style:10} {epoch:2} epochs   validation {score:.8f}", flush=True)
    pick = int(np.argmin(scores))
    if not np.isfinite(scores).all():
        raise ArithmeticError("Nonfinite fit")
    return models[pick], dict(chosen=iterations[pick], loss=scores)


def advance(bias, probabilities, target, rule):
    """Single innovation. Each row updates only itself and only with feedback."""
    change = -probabilities.copy()
    observed = np.flatnonzero(target >= 0)
    change[observed, target[observed]] += 1
    change[target < 0] = 0
    return bias + change @ rule


def trajectory(x, y, order, rule, period):
    """A second, non-autograd implementation used for subsequent forecasts."""
    state = np.zeros((len(order), x.shape[1]), dtype=float)
    costs = 0.0
    count = 0
    for step, ids in enumerate(order.T):
        use = np.flatnonzero(ids >= 0)
        index = ids.clip(min=0)
        p = softmax(x[index] + state)
        target = y[index]
        costs -= np.log(p[use, target[use]]).sum()
        count += (p[use].argmax(-1) == target[use]).sum()
        if (step + 1) % period == 0:
            state = advance(state, p, np.where(ids >= 0, target, -1), rule)
    return float(costs), int(count)
