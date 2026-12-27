"""Let the same Qwen model choose the reach of each proposed change.

Only three output tokens are scored. Nothing generated is ever executed.
Validation summaries contain counts. The prompts contain no dataset text.
"""

from __future__ import annotations

import numpy as np

from hive.live_check import merged

from .learning import PLACEMENTS, apply

OPTIONS = (
    "leave the classifier unchanged",
    "change the shared weights for every request",
    "call the specialist only for the new locale",
)
ROTATIONS = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])


def questions(scores, size):
    if len(scores) != 3 or min(scores) < 0 or max(scores) > size:
        raise ValueError("Invalid validation counts")
    header = (
        "You can edit your own intent classifier. You just received corrections from one "
        "locale. The options below were tested on the same " + str(size) + " practice messages. "
        "Pick the option with the greatest number of correct answers. "
        "If tied, prefer no change, then the shared change, then a local specialist.\n"
    )
    prompts = []
    for order in ROTATIONS:
        lines = [f"{i}. {OPTIONS[k]} ({scores[k]} correct)" for i, k in enumerate(order)]
        prompts.append(header + "\n".join(lines) + "\nReply with just the digit 0, 1 or 2.")
    return prompts


def resolve(logits):
    if np.shape(logits) != (3, 3) or not np.isfinite(logits).all():
        raise ValueError("Expected three finite scores per question")
    digits = np.asarray(logits).argmax(1)
    picks = ROTATIONS[np.arange(3), digits]
    # A three-way split leaves the weights untouched.
    winner = int(np.bincount(picks, minlength=3).argmax())
    return winner, digits.tolist(), picks.tolist()


def read(machine, coords, head, shared, prompts):
    """Temporarily install all prior shared edits before making the next choice."""
    torch = machine.torch
    machine.restored()
    patch = torch.zeros_like(machine.weight)
    idx = torch.as_tensor(coords.slots, device=machine.dev)
    update = coords.raw_delta(head.w, shared)
    patch[:, idx] = torch.as_tensor(update, dtype=patch.dtype, device=patch.device)
    if not bool(torch.isfinite(patch).all()):
        raise ValueError("Nonfinite layer change")
    with torch.inference_mode(), merged(machine.weight, patch):
        machine.pace()
        result = machine.core(**machine.encode(prompts), use_cache=False)
        logits = result.last_hidden_state[:, -1, :] @ machine.digit_outputs.T
        raw = logits.float().cpu().numpy().copy()
        count = int(torch.count_nonzero(machine.weight - machine.original))
    machine.restored()
    return raw, count


def self_route(machine, coords, head, bank, guard, order):
    if sorted(order) != list(range(len(bank))):
        raise ValueError("Every source must appear once")
    routes = np.zeros(len(bank), dtype=int)
    log = []
    for source in order:
        counts = []
        for placement in range(3):
            routes[source] = placement
            trial, _ = apply(head, bank, guard, routes)
            counts.append(int((trial.argmax(1) == guard.y.argmax(1)).sum()))
        # Source is temporarily a call after the loop and cannot enter the shared sum.
        previous = bank[routes == 1].sum(0)
        raw, changed = read(machine, coords, head, previous, questions(counts, len(guard)))
        choice, digits, decoded = resolve(raw)
        routes[source] = choice
        log.append(
            dict(
                locale=int(source),
                correct=counts,
                digits=digits,
                choices=decoded,
                placement=PLACEMENTS[choice],
                maximizer=bool(counts[choice] == max(counts)),
                edited_weights=changed,
            )
        )
    return routes, log
