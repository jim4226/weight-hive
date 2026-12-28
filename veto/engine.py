"""Evaluate each path on the same Qwen, without supplying a source ID to a decision."""

from __future__ import annotations

import numpy as np
import torch

from articles import features
from dose import engine as matched
from shelf import engine as shelf, place
from . import rules

BLOCK = 8
BATCH = 4


def _states(rt, ids, histories, updates, nearest, local, scale):
    r, z = features.extract(rt.core, ids)
    delta = updates.proposals(z)
    write = r + delta.sum(1) * matched.STEP * scale.to(r.dtype)
    selected = delta[torch.arange(len(r), device=r.device), nearest]
    call = r + selected * matched.STEP * local[nearest, None, None].to(r.dtype)
    options = [r, write, call]
    for hist in histories:
        data = torch.cat([hist.expand(len(r), -1), ids], dim=1)
        raw, _ = features.extract(rt.core, data, keys=False)
        options.append(raw[:, -ids.shape[1] :])
    return torch.stack(options, dim=2)


def _logits(vocab, hidden):
    return features.normalize(hidden, vocab.eps) @ vocab.table.T


def _losses(vocab, hidden, y):
    """Candidate likelihoods. The winning token is computed without the label."""
    n, t, k, _ = hidden.shape
    if (n, t) != y.shape or k != 7:
        raise ValueError("Shape mismatch in candidate table")
    logp = []
    winners = []
    for start in range(0, t, BLOCK):
        cut = slice(start, start + BLOCK)
        scores = _logits(vocab, hidden[:, cut])
        top = scores.argmax(-1)
        prob = scores.log_softmax(-1)
        targets = y[:, cut, None, None].expand(-1, -1, k, 1)
        logp.append(prob.gather(-1, targets).squeeze(-1).double())
        winners.append(top)
        del scores, prob
    return -torch.cat(logp, 1), torch.cat(winners, 1)


def _mixtures(vocab, hidden, loss, weights):
    """Score exact target mass in double precision and choose over the full vocabulary."""
    stacked = torch.stack(list(weights.values()), dim=2)
    n, t, m, k = stacked.shape
    if hidden.shape[:3] != (n, t, k) or loss.shape != (n, t, k):
        raise ValueError("Mixture dimensions")
    target = -torch.logsumexp(stacked.log() - loss.unsqueeze(2), dim=-1)
    out = []
    for start in range(0, t, BLOCK):
        cut = slice(start, start + BLOCK)
        x = _logits(vocab, hidden[:, cut])
        probs = x.softmax(-1)
        del x
        rows = stacked[:, cut].flatten(0, 1).float()
        winners = torch.bmm(rows, probs.flatten(0, 1)).argmax(dim=-1).view(n, -1, m)
        out.append(winners)
        del probs
    tops = torch.cat(out, 1)
    return {k: (target[:, :, i], tops[:, :, i]) for i, k in enumerate(weights)}


def _choose(table, idx):
    if idx.ndim == 1:
        idx = idx[:, None].expand(-1, table.shape[1])
    return table.gather(2, idx.unsqueeze(-1)).squeeze(-1)


def _meta(selection, weights, pick, stop, chosen, i):
    def source(k):
        return int(selection[k][i]) - 2

    def mass(k):
        return float(weights[k][i, :, 3:].sum(-1).mean())

    picked = pick[i]
    return dict(
        nearest=source("nearest"),
        best=source("best"),
        gains=selection["gains"][i].tolist(),
        start=float(weights["revisit"][i, 0, 3:].sum()),
        mass=[mass(k) for k in ("revisit", "nearby", "all", "all_routes")],
        picked=int((picked > 0).sum()),
        switches=int((picked[1:] != picked[:-1]).sum()),
        extra=int(stop[i]),
        final=int(chosen[i]) if int(chosen[i]) < 1 else int(chosen[i]) - 2,
    )


def _request_batch(rt, vocab, prefix, queries, history, updates, nearest, local, scale):
    # This call scores the prefix in isolation before a larger input is forwarded.
    pre = _states(rt, prefix, history, updates, nearest, local, scale)
    cost, _ = _losses(vocab, pre[:, :-1], vocab.indices(prefix[:, 1:]))
    choice = rules.select(cost, nearest)
    del pre
    # The causal transformer may see at most 127 of 128 tokens as inputs.
    hidden = _states(rt, queries[:, :-1], history, updates, nearest, local, scale)[:, 31:]
    y = vocab.indices(queries[:, 32:])
    loss, winners = _losses(vocab, hidden, y)
    weights, pick, stop, chosen = rules.policy(choice, loss)
    pred = _mixtures(vocab, hidden, loss, weights)
    for key, column in dict(**choice["fixed"], pick=pick).items():
        pred[key] = _choose(loss, column), _choose(winners, column)
    # Keep all direct comparisons for counterfactual auditing. Do not use owner IDs.
    results = []
    for i in range(len(y)):

        def collect(pair):
            return pair[0][i], pair[1][i]

        direct = matched._record(
            {
                "leave": collect(pred["leave"]),
                **{j: (loss[i, :, j], winners[i, :, j]) for j in range(7)},
            },
            y[i],
        )
        scores = matched._record({k: collect(v) for k, v in pred.items()}, y[i])
        results.append(
            dict(
                **_meta(choice, weights, pick, stop, chosen, i),
                metrics=scores,
                options=[direct[k] for k in range(7)],
            )
        )
    return results


@torch.inference_mode()
def measure(rt, vocab, group, seed):
    enrollment, queries, truth = shelf.split(group, np.random.default_rng(seed))
    updates, profiles = shelf.learn(rt, vocab, enrollment)
    local, scale = matched.scales(updates.dense(matched.STEP))
    activation = shelf.inspect_prefix(rt, queries[:, :32].copy(), profiles)[0]
    nearest = torch.tensor(
        [int(v).bit_length() - 1 for v in place.routes(activation, -1)], device=rt.dev
    )
    histories = torch.as_tensor(enrollment.reshape(4, 256), device=rt.dev)
    rows = []
    for start in range(0, 12, BATCH):
        cut = slice(start, start + BATCH)
        ids = torch.as_tensor(queries[cut], device=rt.dev)
        prefix = ids[:, :32].clone()
        res = _request_batch(rt, vocab, prefix, ids, histories, updates, nearest[cut], local, scale)
        rows.extend(res)
        rt.pace()
    # Only the reporting pass knows the correct history. Use 1 to 4, 0 for new.
    for code, row in zip(truth, rows, strict=True):
        row["owner"] = int(code).bit_length()
        j = row["owner"]
        row["metrics"]["identity"] = row["options"][j + 2 if j else 0].copy()
    if not rt.restored():
        raise RuntimeError("Checkpoint changed during the measurement")
    return rows
