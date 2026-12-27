"""Post-hoc placement ranks and score ceilings for the frozen speech experiment."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

from hive.intent_data import digest
from scope.capture import load
from scope.edits import Head, indices
from scope.study import write_new

from .learning import apply, as_batch
from .rotate import checked, routes
from .speech_study import STATE, inputs

LOCK = "3a7f7f8adc87fcb52f689ebc47084a80007442570e6a7bb195efc14031bc395b"
ORDER = "13a845bfa0819342cd46be92e5c40b7761a0e002563c47651cebfdb8a636fab3"


def shared_hits(base, effects, group, truth):
    """Count correct predictions by locale for each possible subset of shared writes."""
    n = len(effects)
    rows, classes = base.shape
    group, truth = indices(group, n), indices(truth, classes)
    if (
        effects.shape != (n, rows, classes)
        or len(group) != rows
        or len(truth) != rows
        or not np.isfinite(base).all()
        or not np.isfinite(effects).all()
    ):
        raise ValueError("Invalid score arrays")
    table = np.empty((1 << n, n), dtype=int)
    row = np.arange(rows)
    closest = np.inf

    def visit(mask, start, scores):
        nonlocal closest
        winners = scores.argmax(1)
        table[mask] = np.bincount(group[winners == truth], minlength=n)
        # Audit potential changes from adding precomputed effects in floating point.
        other = scores.copy()
        other[row, winners] = -np.inf
        closest = min(closest, (scores[row, winners] - other.max(1)).min())
        for g in range(start, n):
            visit(mask | (1 << g), g + 1, scores + effects[g])

    visit(0, 0, base)
    return table, closest


def distribution(hist):
    """The central 95% range uses the inverse empirical CDF, with ties retained."""
    n = sum(hist.values())
    if n < 1:
        raise ValueError("Empty comparison")
    bins = sorted(hist.items())

    def quantile(fortieths):
        total = 0
        for value, freq in bins:
            total += freq
            if 40 * total >= fortieths * n:
                return value

    return {
        "policies": n,
        "mean_correct": sum(value * freq for value, freq in bins) / n,
        "central_95": [quantile(1), quantile(39)],
        "best_correct": bins[-1][0],
        "histogram": [[value, freq] for value, freq in bins],
    }


def rank(hist, correct):
    return {
        "lower": sum(freq for value, freq in hist.items() if value < correct),
        "tied": hist[correct],
        "higher": sum(freq for value, freq in hist.items() if value > correct),
    }


def enumerate_scores(table, sizes, writes, calls, references):
    """Reuse the next larger write set to score a call on its own locale only."""
    n = len(sizes)
    if table.shape != (1 << n, n) or not 0 <= writes <= writes + calls <= n:
        raise ValueError("Invalid placement dimensions")
    targets = {}
    for name, placement in references.items():
        route = indices(placement, 3)
        shared = np.flatnonzero(route == 1).tolist()
        local = np.flatnonzero(route == 2).tolist()
        if len(route) != n or len(shared) != writes or len(local) != calls:
            raise ValueError("Reference has different placement counts")
        mask = sum(1 << g for g in shared)
        hits = sum(int(table[mask | ((1 << g) if g in local else 0), g]) for g in range(n))
        targets[name] = {"correct": hits, "calls": int(sizes[local].sum())}

    hist = Counter()
    matched = {v["calls"]: Counter() for v in targets.values()}
    ceiling = 0
    for mask, base in enumerate(table):
        available = [g for g in range(n) if not mask & (1 << g)]
        gain = {g: int(table[mask | (1 << g), g] - base[g]) for g in available}
        score = int(base.sum())
        ceiling = max(ceiling, score + sum(max(0, d) for d in gain.values()))
        if mask.bit_count() != writes:
            continue
        for local in combinations(available, calls):
            correct = score + sum(gain[g] for g in local)
            cost = sum(int(sizes[g]) for g in local)
            hist[correct] += 1
            if cost in matched:
                matched[cost][correct] += 1
    if sum(hist.values()) != comb(n, writes) * comb(n - writes, calls):
        raise ValueError("Incomplete enumeration")
    for result in targets.values():
        subset = matched[result["calls"]]
        correct = result["correct"]
        if not subset[correct]:
            raise ValueError("Missing reference")
        result["all"] = rank(hist, correct)
        result["same_calls"] = dict(**distribution(subset), **rank(subset, correct))
    return {
        "placement_counts": {"write": writes, "call": calls, "leave": n - writes - calls},
        "distribution": distribution(hist),
        "references": targets,
        "unrestricted": {"policies": 3**n, "best_correct": ceiling},
    }


def run(a):
    if digest(a.lock) != LOCK or digest(a.record) != ORDER:
        raise ValueError("Expected published speech and order locks")
    archive = checked(a)
    primary = json.loads((a.lock.parent / "summary.json").read_bytes())
    rotated = json.loads((a.record.parent / "rotation.json").read_bytes())
    if (primary["lock"], rotated["lock"]) != (LOCK, ORDER) or primary["test_features"] != digest(
        a.cache / "hold.npz"
    ):
        raise ValueError("Changed test archive")
    labels, codes, data, _, _, coords, _ = inputs(a.root, a.cache)
    rows = data["hold"]
    hold = as_batch(coords, load(a.cache, "hold", rows), rows, len(labels), labels=False)
    truth = np.array([r.label for r in rows])
    with np.load(a.cache / STATE, allow_pickle=False) as state:
        head = Head(state["head"], state["bias"])
        bank = state["updates"]
        stored = routes(archive, state)
    if len(codes) != len(bank) or len(bank) != 14 or len(rows) != 2658:
        raise ValueError("Unexpected study dimensions")
    refs = {key: stored[key] for key in ("centered", "count")}
    table, gap = shared_hits(head(hold.x), hold.z @ bank, hold.group, truth)
    if gap <= 1e-10:
        raise ValueError("Near-tied logits require direct inspection")
    report = enumerate_scores(table, np.bincount(hold.group), 8, 3, refs)
    for name, route in refs.items():
        scores, called = apply(head, bank, hold, route)
        replay = {"correct": int((scores.argmax(1) == truth).sum()), "calls": int(called.sum())}
        for key, value in replay.items():
            if report["references"][name][key] != value or rotated[key][name] != value:
                raise ValueError(f"{name} failed direct replay")
            if name == "count" and primary[key][name] != value:
                raise ValueError("Count result changed")
    return dict(lock=LOCK, order=ORDER, rows=len(rows), **report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("cache/minds"))
    cli.add_argument("--cache", type=Path, default=Path("cache/speech"))
    cli.add_argument("--lock", type=Path, default=Path("results/speech/lock.json"))
    cli.add_argument("--record", type=Path, default=Path("results/speech/order.json"))
    cli.add_argument("--out", type=Path, default=Path("runs/speech/enumeration.json"))
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError("Use a new output path")
    summary = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.out, summary)
    print(json.dumps(summary, allow_nan=False))
