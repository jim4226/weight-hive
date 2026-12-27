"""Read pinned Google GoEmotions CSVs and group single-choice ratings by comment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path("cache/perspective")
URL = "https://storage.googleapis.com/gresearch/goemotions/data/full_dataset/"
FILES = {
    "goemotions_1.csv": (
        14174600,
        "cac049036bad5d68d1081f72b65f2cc51e4df82af05e3e22cfa747051cac1af3",
    ),
    "goemotions_2.csv": (
        14173154,
        "f699ecc5aa425c1720c1d02475f1e41815244b680bd75b282eb770d2c76cd84d",
    ),
    "goemotions_3.csv": (
        14395164,
        "467f1e7191af00f2e76cc7f425885c2dc304bea8aff284b10e8c460d22f2e1af",
    ),
}
HEADER = [
    "text",
    "id",
    "author",
    "subreddit",
    "link_id",
    "parent_id",
    "created_utc",
    "rater_id",
    "example_very_unclear",
]
STAGES = ("fit", "feedback", "tune", "test")


@dataclass(frozen=True, slots=True)
class Item:
    text: str
    key: str
    votes: tuple[tuple[int, int], ...]


def fingerprint(items) -> str:
    """Hash every field in iteration order. Only the digest belongs in an archive."""
    h = hashlib.sha256()
    for item in items:
        record = [item.text, item.key, item.votes]
        h.update(json.dumps(record, separators=(",", ":"), ensure_ascii=False).encode("utf8"))
        h.update(b"\n")
    return h.hexdigest()


def verified(stream, name):
    size, expected = FILES[name]
    payload = stream.read(size + 1)
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Unexpected GoEmotions file: {name}")
    return payload


def prepare(root: Path = ROOT):
    """Only fetch missing files. Check length and hash before writing any data."""
    root.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = root / name
        if path.exists():
            with path.open("rb") as src:
                verified(src, name)
            continue
        request = Request(URL + name, headers={"Accept-Encoding": "identity"})
        with urlopen(request, timeout=60) as src:
            if src.status != 200 or src.geturl() != request.full_url:
                raise ValueError("Unexpected GoEmotions response")
            payload = verified(src, name)
        with path.open("xb") as out:
            out.write(payload)


def normalized(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"[\W_]+", " ", folded).strip()


def read_csv(stream, texts, votes):
    reader = csv.reader(stream, strict=True)
    header = next(reader, [])
    labels = tuple(header[len(HEADER) :])
    if (
        header[: len(HEADER)] != HEADER
        or len(labels) != 28
        or len(set(labels)) != 28
        or not all(re.fullmatch("[a-z]+", word) for word in labels)
    ):
        raise ValueError("Unexpected GoEmotions header")
    for row in reader:
        if len(row) != len(header):
            raise ValueError("Malformed GoEmotions row")
        text, source = row[:2]
        rater, unclear, *bits = row[7:]
        if (
            not text.strip()
            or "\x00" in text
            or not re.fullmatch("[a-z0-9]+", source)
            or not re.fullmatch("0|[1-9][0-9]*", rater)
            or unclear not in ("True", "False")
            or not set(bits) <= {"0", "1"}
        ):
            raise ValueError("Invalid GoEmotions field")
        if texts.setdefault(source, text) != text:
            raise ValueError("Conflicting text for one comment")
        if unclear == "True" or bits.count("1") != 1:
            continue
        # An eligible conflict invalidates the pair permanently, regardless of order.
        who, label = int(rater), bits.index("1")
        ratings = votes[source]
        if ratings.setdefault(who, label) != label:
            ratings[who] = None
    return labels


def stage(key):
    # Compare the first unsigned 64 bits divided by 2**64 without floating-point rounding.
    value = int(key[:16], 16) * 100
    return STAGES[sum(value >= cut * (1 << 64) for cut in (45, 70, 80))]


def partition(texts, votes, minimum=200):
    """Enforce both eligibility thresholds even when dropping one side affects the other."""
    keys = {source: normalized(text) for source, text in texts.items()}
    copies = Counter(keys.values())
    eligible = {
        source: [(r, y) for r, y in ratings.items() if y is not None]
        for source, ratings in votes.items()
        if copies[keys[source]] == 1
    }
    while True:
        eligible = {source: row for source, row in eligible.items() if len(row) >= 2}
        counts = Counter(r for row in eligible.values() for r, _ in row)
        if all(num >= minimum for num in counts.values()):
            break
        eligible = {
            source: [(r, y) for r, y in row if counts[r] >= minimum]
            for source, row in eligible.items()
        }
    ordinal = {r: i for i, r in enumerate(sorted(counts))}
    groups = {name: [] for name in STAGES}
    for source, row in eligible.items():
        key = hashlib.sha256(("wh-perspective-1:" + source).encode("utf8")).hexdigest()
        pairs = tuple(sorted((ordinal[r], y) for r, y in row))
        groups[stage(key)].append(Item(texts[source], key, pairs))
    for items in groups.values():
        items.sort(key=lambda item: item.key)
    return len(ordinal), groups


def load(root: Path = ROOT) -> tuple[tuple[str, ...], int, dict[str, list[Item]]]:
    """Read the private cache offline. The public CSV header fixes the class order."""
    texts, votes = {}, defaultdict(dict)
    labels = None
    for name in FILES:
        with (root / name).open("rb") as src:
            payload = verified(src, name)
        with io.TextIOWrapper(io.BytesIO(payload), encoding="utf8", newline="") as stream:
            current = read_csv(stream, texts, votes)
        if labels is not None and labels != current:
            raise ValueError("Class order changed between files")
        labels = current
    count, groups = partition(texts, votes)
    if not labels or not count or not all(groups.values()):
        raise ValueError("Empty GoEmotions split")
    return labels, count, groups


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "check"))
    cli.add_argument("--root", type=Path, default=ROOT)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.root)
    _, readers, parts = load(args.root)
    print(f"{readers} readers")
    for name, items in parts.items():
        print(name, len(items), "comments,", sum(len(x.votes) for x in items), "assignments")
