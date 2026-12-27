"""Replay isolated MInDS-14 proposals from cached features, validation first, then test."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from forwarding.enumerate_routes import LOCK, ORDER
from forwarding.learning import as_batch
from forwarding.rotate import checked
from forwarding.speech_study import STATE, inputs
from hive.intent_data import digest
from scope.capture import load
from scope.edits import Head, finite_2d, indices

SUMMARY = "67daa71d96e36b57f9f48dc39e7c06f4ffe77f8fc7b00f1aab76d86a7c9b59ff"


def isolated(head, bank, query):
    """Apply every proposal to every row, always starting with the unchanged head."""
    if query.y is not None:
        raise ValueError("Expected predictions without targets")
    scores = finite_2d(head(query.x))
    if (bank.ndim != 3 or not len(bank) or bank.shape[1:] != (query.z.shape[1], scores.shape[1])
            or len(query.z) != len(scores)):
        raise ValueError("Incompatible speech update bank")
    columns = [finite_2d(scores + query.z @ update).argmax(1) for update in bank]
    return scores.argmax(1), np.column_stack(columns)


def batch(head, bank, coords, raw, rows, recordings):
    n = head.w.shape[1]
    query = as_batch(coords, raw, rows, n, labels=False)
    base, winners = isolated(head, bank, query)
    owners = indices(query.group, len(bank))
    targets = indices(np.array([r.label for r in rows]), n)
    # Use the original recording groups. Only dense, split-local codes leave this function.
    _, cluster = np.unique([recordings[r.source] for r in rows], return_inverse=True)
    return base, winners, owners, targets, cluster


def check_tune(data, history):
    # The published self-vote left every proposal unused. Each trial therefore began
    # at the same initial head and independently checks one entire validation column.
    base, winners, owners, targets, _ = data
    if len(history) != winners.shape[1]:
        raise ValueError("Validation proposal coverage changed")
    for j, event in enumerate(history):
        shared = winners[:, j]
        local = np.where(owners == j, shared, base)
        trials = [int((p == targets).sum()) for p in (base, shared, local)]
        if event["locale"] != j or event["placement"] != "leave" or event["correct"] != trials:
            raise ValueError("Validation proposal disagrees with speech selection")


def check_test(data, codes, summary):
    base, winners, owners, targets, cluster = data
    local = winners[np.arange(len(base)), owners]
    if len(np.unique(cluster)) != summary["group_count"]:
        raise ValueError("Recording group count changed")

    def compare(mask, report):
        n = int(mask.sum())
        hits = [int((p[mask] == targets[mask]).sum()) for p in (base, local)]
        if (report["rows"] != n or hits != [report["correct"][k] for k in ("initial", "call")]
                or [report["calls"][k] for k in ("initial", "call")] != [0, n]):
            raise ValueError("Speech initial or locale-only replay changed")

    compare(np.ones(len(base), dtype=bool), summary)
    for g, code in enumerate(codes):
        compare(owners == g, summary["by_locale"][code])


def batches(*, root=Path("cache/minds"), cache=Path("cache/speech"),
            lock=Path("results/speech/lock.json"), record=Path("results/speech/order.json")):
    """Yield (base, winners, owners, targets, cluster) for tune and then the opened test.

    winners[i, j] is the top label for row i under proposal j alone. No locale
    filtering is applied to these columns. Cluster numbers restart in each split.
    """
    if digest(lock) != LOCK or digest(record) != ORDER:
        raise ValueError("Expected published speech and order locks")
    checked(SimpleNamespace(lock=lock, record=record, cache=cache))
    plan = json.loads(lock.read_bytes())
    labels, codes, parts, recordings, mask, coords, raw = inputs(root, cache)
    del raw
    with np.load(cache / STATE, allow_pickle=False) as state:
        head = Head(state["head"], state["bias"])
        bank = state["updates"]
    if (len(labels) != 14 or len(codes) != 14 or codes != plan["order"]
            or mask.sum() != plan["early"] or bank.shape != (14, 1024, 14)
            or head.w.shape != (896, 14) or head.bias.shape != (14,)):
        raise ValueError("Unexpected speech study dimensions or order")

    rows = parts["tune"]
    tune = batch(head, bank, coords, load(cache, "tune", rows), rows, recordings)
    check_tune(tune, plan["history"]["self"])
    yield tune

    path = lock.parent / "summary.json"
    if digest(path) != SUMMARY:
        raise ValueError("Expected published speech summary")
    summary = json.loads(path.read_bytes())
    if summary["lock"] != LOCK or summary["test_features"] != digest(cache / "hold.npz"):
        raise ValueError("Changed speech test features")
    rows = parts["hold"]
    test = batch(head, bank, coords, load(cache, "hold", rows), rows, recordings)
    check_test(test, codes, summary)
    yield test
