"""Validation-only option order diagnostic, specified after the first vote history."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from itertools import permutations
from pathlib import Path

import numpy as np

from direct.run import Machine
from hive.intent_data import digest
from scope.capture import load
from scope.edits import Head
from scope.study import write_new

from .learning import PLACEMENTS, apply, as_batch
from .speech_stats import paired
from .speech_study import STATE, inputs, validate
from .vote import questions, read

ORDERS = np.array(list(permutations((0, 1, 2))))
TAGS = ("balanced", "centered")
HERE = Path(__file__).resolve().parent


def all_orders(scores, n):
    """Preserve the original prompt, varying only the assignment of digits."""
    first = questions(scores, n)[0].splitlines()
    if len(first) != 5 or any(not first[i + 1].startswith(str(i) + ". ") for i in range(3)):
        raise ValueError("Question format changed")
    return [
        "\n".join(
            [first[0]] + [str(j) + first[k + 1][1:] for j, k in enumerate(perm)] + [first[-1]]
        )
        for perm in ORDERS
    ]


def choose(observed, neutral=None):
    a = np.array(observed, dtype=np.float64, copy=True)
    if a.shape != (6, 3):
        raise ValueError("Need six orders and three actions")
    if neutral is not None:
        if np.shape(neutral) != a.shape:
            raise ValueError("Missing control scores")
        a -= neutral
    if not np.isfinite(a).all():
        raise ValueError("Invalid scores")
    a -= a.mean(1, keepdims=True)
    scores = np.take_along_axis(a, np.argsort(ORDERS, axis=1), axis=1).mean(0)
    winner = np.flatnonzero(scores >= scores.max() - 1e-12)[0]
    return int(winner), scores.tolist()


def decisions(machine, coords, head, bank, guard, tag):
    route = np.zeros(len(bank), dtype=int)
    log = []
    truth = guard.y.argmax(1)
    for r in range(len(route)):
        counts = []
        for a in range(3):
            route[r] = a
            pred, _ = apply(head, bank, guard, route)
            counts.append(int((pred.argmax(1) == truth).sum()))
        shared = bank[route == 1].sum(0)
        prompts = all_orders(counts, len(guard))
        if tag == "centered":
            prompts += all_orders([counts[0]] * 3, len(guard))
        raw, changed = read(machine, coords, head, shared, prompts)
        zero = raw[6:] if tag == "centered" else None
        action, score = choose(raw[:6], zero)
        route[r] = action
        log.append(
            dict(
                locale=r,
                correct=counts,
                placement=PLACEMENTS[action],
                votes=raw.tolist(),
                combined=score,
                edited_weights=changed,
            )
        )
    return log


def code():
    return hashlib.sha256(
        b"".join(
            (HERE / k).read_text(encoding="utf8").encode("utf8") for k in ("rotate.py", "rotate.md")
        )
    ).hexdigest()


def checked(a):
    validate(a.lock, a.cache)
    obj = json.loads(a.record.read_bytes())
    if obj["code"] != code() or obj["prior"] != digest(a.lock):
        raise ValueError("Rotation rule changed")
    for tag in TAGS:
        for item in obj[tag]:
            raw = np.array(item["votes"])
            winner, score = choose(raw[:6], raw[6:] if tag == "centered" else None)
            if PLACEMENTS[winner] != item["placement"] or not np.allclose(score, item["combined"]):
                raise ValueError("Stored decision changed")
    return obj


def routes(archive, state):
    assignment = {
        k: np.array([PLACEMENTS.index(row["placement"]) for row in archive[k]]) for k in TAGS
    }
    assignment["self"] = state["self"]
    assignment["count"] = state["count"]
    assignment["write"] = np.ones(len(assignment["self"]), dtype=int)
    return assignment


def execute(a):
    validate(a.lock, a.cache)
    if not 0 <= a.pause <= 120:
        raise ValueError("Invalid pause")
    names, _, data, ids, _, coords, _ = inputs(a.root, a.cache)
    with np.load(a.cache / STATE, allow_pickle=False) as f:
        head = Head(f["head"], f["bias"])
        bank = f["updates"]
        if a.stage == "freeze":
            if (
                (a.cache / "hold.npz").exists()
                or (a.cache / "hold.json").exists()
                or a.record.exists()
            ):
                raise FileExistsError("Need fresh validation data")
            guard = as_batch(coords, load(a.cache, "tune", data["tune"]), data["tune"], len(names))
            m = Machine(a.assets, a.device, lambda: time.sleep(a.pause))
            obj = {"code": code(), "prior": digest(a.lock), "device": a.device}
            for tag in TAGS:
                obj[tag] = decisions(m, coords, head, bank, guard, tag)
                print(tag, [t["placement"] for t in obj[tag]], flush=True)
            obj["restored"] = m.restored()
            a.record.parent.mkdir(parents=True, exist_ok=True)
            write_new(a.record, obj)
            print("Locked", digest(a.record))
        else:
            archive = checked(a)
            records = data["hold"]
            hold = as_batch(
                coords, load(a.cache, "hold", records), records, len(names), labels=False
            )
            labels = np.array([r.label for r in records])
            groups = np.array([ids[r.source] for r in records])
            pred = {}
            calls = {}
            for k, route in routes(archive, f).items():
                scores, mask = apply(head, bank, hold, route)
                pred[k] = scores.argmax(1)
                calls[k] = int(mask.sum())
            hist = {
                k + "_minus_" + t: paired(pred[k], pred[t], labels, groups)
                for k in TAGS
                for t in ("self", "count", "write")
            }
            tally = {k: int((v == labels).sum()) for k, v in pred.items()}
            a.out.parent.mkdir(parents=True, exist_ok=True)
            write_new(
                a.out,
                dict(
                    lock=digest(a.record),
                    rows=len(labels),
                    calls=calls,
                    correct=tally,
                    comparisons=hist,
                ),
            )
            print(tally, calls)


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    for n, s in [
        ("lock", "cache/speech/lock.json"),
        ("record", "cache/speech/order.json"),
        ("assets", "assets"),
        ("root", "cache/minds"),
        ("cache", "cache/speech"),
    ]:
        cli.add_argument("--" + n, type=Path, default=Path(s))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--pause", type=float, default=0)
    return cli


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("stage", choices=["freeze", "score"])
    parser.add_argument("--out", type=Path, default=Path("runs/speech/rotation.json"))
    execute(parser.parse_args())
