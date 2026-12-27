"""Split parallel MASSIVE messages by source ID, before encoding or scoring."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tarfile

import numpy as np

from direct.core import load_rows
from hive.intent_data import CLINC_FILES, digest, normalized
from replication.data import ARCHIVE, CHECKSUM

LOCALES = ("en-US", "es-ES", "de-DE", "fr-FR")
TRAIN = {"base": 2000, "write": 3200, "guard": 2200, "tune": 1600}
SEED = 271226
N_LABELS = 60


@dataclass(frozen=True)
class Entry:
    source: int
    region: int
    text: str
    label: int


def fingerprint(items):
    """Unambiguous, platform independent content hash. No text exported."""
    s = hashlib.sha256()
    for x in items:
        record = [x.source, x.region, x.text, x.label]
        s.update((json.dumps(record, ensure_ascii=False) + "\n").encode("utf8"))
    return s.hexdigest()


def prior_texts(root):
    other = root / "clinc" / "data_full.json"
    if digest(other) != CLINC_FILES["data/data_full.json"]:
        raise ValueError("Unexpected CLINC version")
    seen = {normalized(q) for rows in json.loads(other.read_bytes()).values() for q, _ in rows}
    for part in ("train", "test"):
        for label_rows in load_rows(root, part).values():
            seen.update(normalized(q) for _, q in label_rows)
    return seen


def read_locales(file, codes=LOCALES):
    if digest(file) != CHECKSUM:
        raise ValueError("Unexpected MASSIVE version")
    want = {f"1.0/data/{c}.jsonl": c for c in codes}
    data = {}
    with tarfile.open(file, "r|gz") as archive:
        for member in archive:
            if member.name not in want:
                continue
            region = want[member.name]
            if region in data or not member.isfile() or member.size > 40_000_000:
                raise ValueError("Invalid archive entry")
            rows = {}
            with archive.extractfile(member) as src:
                for raw in src:
                    v = json.loads(raw)
                    i = int(v["id"])
                    if i in rows or v["locale"] != region:
                        raise ValueError("Duplicate ID or incorrect locale")
                    rows[i] = (v["partition"], v["intent"], v["utt"])
            if len(rows) != 16521:
                raise ValueError("Unexpected corpus size")
            data[region] = rows
    return [data[k] for k in codes]


def eligible(data, seen):
    """Reject a family if any translation duplicates any message, regardless of label."""
    keys = [{k: normalized(v[2]) for k, v in d.items()} for d in data]
    counts = Counter(text for by_id in keys for text in by_id.values())
    ref = {k: v[:2] for k, v in data[0].items()}
    if any({k: v[:2] for k, v in d.items()} != ref for d in data[1:]):
        raise ValueError("Cross-language alignment changed")
    return [
        i for i in sorted(ref)
        if all((word := locale[i]) and counts[word] == 1 and word not in seen for locale in keys)
    ]


def split(data, seen, sizes=TRAIN, seed=SEED):
    ids = eligible(data, seen)
    ref = data[0]
    labels = sorted({v[1] for v in ref.values() if v[0] == "train"})
    index = {v: k for k, v in enumerate(labels)}

    def make(i, l):
        return Entry(int(i), int(l), data[l][i][2], index[ref[i][1]])

    train = [k for k in ids if ref[k][0] == "train"]
    rng = np.random.default_rng(seed)
    rng.shuffle(train)
    # Seed the initial model with at least one example of every available intent.
    first = {}
    for k in train:
        first.setdefault(ref[k][1], k)
    if len(first) != len(labels) or min(sizes.values()) < 1 or sum(sizes.values()) > len(train):
        raise ValueError("Not enough training examples")
    chosen = set(first.values())
    order = list(first.values()) + [k for k in train if k not in chosen]
    result = {}
    offset = 0
    for part, size in sizes.items():
        selected = order[offset:offset + size]
        language = np.arange(size) % len(data)
        rng.shuffle(language)
        result[part] = [make(k, l) for k, l in zip(selected, language, strict=True)]
        offset += size
    # Prior English studies used the official test set. No test IDs enter this comparison.
    result["hold"] = [make(k, l) for k in ids if ref[k][0] == "dev" for l in range(len(data))]
    return labels, result


def corpus(root):
    labels, parts = split(read_locales(root / ARCHIVE), prior_texts(root))
    if len(labels) != N_LABELS or len(set(r.label for r in parts["base"])) != N_LABELS:
        raise ValueError("Incomplete intent coverage")
    return labels, parts


def manifest(labels, parts):
    return {
        "locales": list(LOCALES),
        "labels": labels,
        "partitions": {
            key: dict(count=len(a), families=len({r.source for r in a}), sha256=fingerprint(a))
            for key, a in parts.items()
        },
    }


def checked(root):
    labels, parts = corpus(root)
    if manifest(labels, parts) != json.loads(Path(__file__).with_name("split.json").read_bytes()):
        raise ValueError("Different source split")
    return labels, parts


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--write-manifest", type=Path)
    args = cli.parse_args()
    content = manifest(*corpus(args.assets))
    if args.write_manifest is not None:
        with args.write_manifest.open("xb") as out:
            out.write((json.dumps(content, indent=2) + "\n").encode())
    print(content["partitions"])
