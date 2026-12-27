"""Versioned inputs for the fresh replication. No extraction to disk."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from hive.compare import ACTIVE
from hive.intent_data import SEEDS, digest, fetch

ARCHIVE = "amazon-massive-dataset-1.0.tar.gz"
URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/" + ARCHIVE
CHECKSUM = "7df623fd2d300a4d235d6ee5bd396c9a28258d3a0ccb29abdb054506eba153f8"
FILE = "1.0/data/en-US.jsonl"
FILE_SHA = "c70f75c6a543a26e249ec383df67733ad9b1066f6c0406c2e04a3f03356e407e"
N = 384


@dataclass(frozen=True)
class Item:
    text: str
    target: int


@dataclass(frozen=True)
class Task:
    labels: tuple[str, ...]
    train: tuple[Item, ...]
    test: tuple[Item, ...]
    draws: dict[int, np.ndarray]
    used: np.ndarray


def plan(labels, rows):
    order = {v: i for i, v in enumerate(labels)}
    train, test = [], []
    for t in rows:
        if t["intent"] not in order:
            continue
        item = Item(t["utt"], order[t["intent"]])
        if t["partition"] == "train" and item.target < ACTIVE:
            train.append(item)
        if t["partition"] == "test":
            test.append(item)
    draws = {seed: np.random.default_rng(seed).choice(len(train), N, replace=False) for seed in SEEDS}
    unique = np.unique(np.concatenate(list(draws.values())))
    return Task(tuple(labels), tuple(train), tuple(test), draws, unique)


def tasks(root: Path, *, download=False):
    file = root / ARCHIVE
    if download:
        fetch(URL, file, CHECKSUM)
    if digest(file) != CHECKSUM:
        raise ValueError("Unexpected archive")
    with tarfile.open(file, mode="r|gz") as archive:
        for entry in archive:
            if entry.name != FILE:
                continue
            if not entry.isfile() or entry.size != 3904197:
                raise ValueError("Unexpected data file")
            with archive.extractfile(entry) as data:
                raw = data.read()
            break
        else:
            raise ValueError("Missing English split")
    if hashlib.sha256(raw).hexdigest() != FILE_SHA:
        raise ValueError("Unexpected file hash")
    rows = [json.loads(row) for row in raw.splitlines()]
    names = sorted({r["intent"] for r in rows if r["partition"] == "train"})
    if len(names) != 60 or len(rows) != 16521 or {r["locale"] for r in rows} != {"en-US"}:
        raise ValueError("Unexpected label set or data length")
    shuffle = np.random.default_rng(97211).permutation(names).tolist()
    groups = [plan(shuffle[i : i + 20], rows) for i in range(0, 60, 20)]
    if sum(len(g.test) for g in groups) != 2974:
        raise ValueError("Not all test rows accounted for")
    return groups
