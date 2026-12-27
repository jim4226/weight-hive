"""Prepare the three HINT3 v2 training files. Test access requires a frozen policy."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

from hive.intent_data import normalized

CACHE = Path("cache/transfercase")
REVISION = "99965c892ea9a6801a87083d3861b0b04c91a4e7"
ROOT = f"https://raw.githubusercontent.com/hellohaptik/HINT3/{REVISION}/dataset/v2"
BOTS = ("curekart", "powerplay11", "sofmattress")
OUT = "no_nodes_detected"
PRIOR_TRAIN = (
    {28, 142, 149, 157, 182},
    {90, 92, 264, 398, 401, 403, 404, 406, 414, 443, 444, 445, 447, 448, 449, 450,
     451, 452, 453, 455},
    {211, 263, 269, 276},
)
PRIOR_TEST = (
    {88, 274, 379, 413, 429, 635, 798, 830, 974},
    {82, 187, 204, 965},
    {84, 100},
)
SHA = {
    "train": (
        "99620b357d20801cbbebe2823d606d1afecd9414074d97a7386aaf2493f8911f",
        "16847d06e62244ef902fe62a61261e8daec61d14335e535fcddf1752a8c8449b",
        "0addf4dc4b9df1e71509da5318d5a9f6e9a5d6eb98b9584d55cab3da7badf4b1",
    ),
    "test": (
        "47bf651cafa8b8f476ca4bea3052ee9a29c5bc6a4d841f2162f12ad16064f5a0",
        "a2d5d03202e8ca116444162560647d0a7633c622fa782c09fe5cb7e196d462a9",
        "9c4746f7cf445b5db276260e1c05b9e7b102fa2bca0ce1ace20f51df0ba53aae",
    ),
}


@dataclass(frozen=True)
class Request:
    bot: int
    number: int
    text: str
    intent: str

    @property
    def label(self):
        return self.bot, self.intent

    @property
    def key(self):
        return normalized(self.text)


def _source(cache, part, *, download=False):
    rows = []
    for bot, name in enumerate(BOTS):
        filename = f"{name}_{part}.csv"
        path = cache / "raw" / filename
        if not path.exists() and download:
            with urlopen(f"{ROOT}/{part}/{filename}", timeout=30) as response:
                raw = response.read(100_000)
        else:
            raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != SHA[part][bot]:
            raise ValueError(f"Incorrect HINT3 v2 source for {filename}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
        for i, row in enumerate(reader):
            rows.append(Request(bot, i, row["sentence"].strip(), row["label"].strip().casefold()))
    return rows


def _order(rows):
    # Interleave businesses without using their identities or any labels in the sort.
    return sorted(rows, key=lambda r: hashlib.sha256(r.key.encode()).digest())


def clean_train(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.key:
            groups[row.key].append(row)
    return _order(group[0] for group in groups.values() if len({r.label for r in group}) == 1)


def train(cache=CACHE, *, download=False):
    source = _source(cache, "train", download=download)
    rows = clean_train(r for r in source if r.number not in PRIOR_TRAIN[r.bot])
    if len(rows) != 1326 or len({r.label for r in rows}) != 106 or any(r.intent == OUT for r in rows):
        raise ValueError("Unexpected training vocabulary or row count")
    return rows


def clean_test(rows, blocked):
    # Count duplicate text across all businesses, including unsupported requests.
    n = Counter(r.key for r in rows)
    return _order(
        r for r in rows
        if r.key and n[r.key] == 1 and r.key not in blocked and r.intent != OUT
    )


def heldout(cache=CACHE):
    from .study import check_lock

    check_lock(cache)
    blocked = {r.key for r in _source(cache, "train")}
    rows = _source(cache, "test", download=True)
    blocked.update(r.key for r in rows if r.number in PRIOR_TEST[r.bot])
    return clean_test(rows, blocked)


def audit_prior(assets, cache=CACHE):
    """Rebuild the zero-based exclusion lists using text equality alone."""
    from replication.data import ARCHIVE
    from scope.data import prior_texts, read_locales

    prior = prior_texts(assets)
    for locale in read_locales(assets / ARCHIVE):
        prior.update(normalized(row[2]) for row in locale.values())
    for part, expected in (("train", PRIOR_TRAIN), ("test", PRIOR_TEST)):
        found = tuple(set() for _ in BOTS)
        for r in _source(cache, part):
            if r.key in prior:
                found[r.bot].add(r.number)
        if found != expected:
            raise ValueError(f"Prior overlap list changed for {part}")
        print(part, "prior matches", [len(g) for g in found])


def texts(part, cache=CACHE):
    """Return a plain, deterministic list of strings for neutral feature capture."""
    if part not in ("train", "test"):
        raise ValueError("Choose either train or test")
    rows = train(cache) if part == "train" else heldout(cache)
    return [r.text for r in rows]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("prepare", "audit"))
    cli.add_argument("--cache", type=Path, default=CACHE)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    args = cli.parse_args()
    if args.mode == "prepare":
        rows = train(args.cache, download=True)
        print("Training only", len(rows), "requests", len({r.label for r in rows}), "labels")
        print("Counts", {name: sum(r.bot == i for r in rows) for i, name in enumerate(BOTS)})
    else:
        audit_prior(args.assets, args.cache)
