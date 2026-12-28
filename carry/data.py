"""Read the same classifier heads and examples as the original studies."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from handoff import examples
from handoff.policy import softmax


@dataclass
class Scores:
    z: np.ndarray
    key: np.ndarray
    y: np.ndarray
    experts: int
    advice: object


def readers(sample):
    def fetch(indices, keys):
        shifted = sample.common[indices] + sample.offsets[keys]
        return shifted + np.einsum("ni,nij->nj", softmax(shifted), sample.tools[keys])

    return Scores(sample.common, sample.readers, sample.labels, len(sample.offsets), fetch)


def bank(stage):
    from perspective import speech_adapter as old

    if stage not in ("tune", "hold"):
        raise ValueError("Unknown banking split")
    cache = Path("cache/speech")
    lock = Path("results/speech/lock.json")
    record = lock.with_name("order.json")
    if old.digest(lock) != old.LOCK or old.digest(record) != old.ORDER:
        raise ValueError("Speech protocol changed")
    old.checked(SimpleNamespace(lock=lock, record=record, cache=cache))
    plan = json.loads(lock.read_bytes())
    labels, codes, parts, _, mask, coords, raw = old.inputs(Path("cache/minds"), cache)
    del raw
    if (
        codes != plan["order"]
        or mask.sum() != plan["early"]
        or len(labels) != 14
        or len(codes) != 14
    ):
        raise ValueError("Changed label or locale order")
    with np.load(cache / old.STATE, allow_pickle=False) as state:
        head = old.Head(state["head"], state["bias"])
        changes = state["updates"]
    if stage == "hold":
        prior = lock.with_name("summary.json")
        if old.digest(prior) != old.SUMMARY or json.loads(prior.read_bytes())[
            "test_features"
        ] != old.digest(cache / "hold.npz"):
            raise ValueError("Banking features changed")
    rows = parts[stage]
    data = old.as_batch(coords, old.load(cache, stage, rows), rows, len(labels), labels=False)
    z = head(data.x)

    def fetch(indices, keys):
        return z[indices] + np.einsum("ni,nij->nj", data.z[indices], changes[keys])

    return Scores(
        z, np.asarray(data.group, dtype=int), np.array([r.label for r in rows]), len(changes), fetch
    )


def training(domain):
    """The learner only receives paired scores and keys. No labels leave this function."""
    if domain == "readers":
        d = readers(examples.read("tune"))
        size = 16396
    elif domain == "bank":
        d = bank("tune")
        size = 1139
    else:
        raise ValueError("Unknown training data")
    if len(d.z) != size:
        raise RuntimeError("Changed training data")
    return d.z, d.advice(np.arange(size), d.key), d.key
