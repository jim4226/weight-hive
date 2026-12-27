"""Read PolyAI's original-language MInDS-14 transcripts without fetching audio."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib

from hive.intent_data import digest, normalized
from scope.data import Entry, fingerprint, prior_texts

REVISION = "c4a4bb7b9037f8cb1e0bb046c635f54d8d445195"
URL = f"https://huggingface.co/datasets/PolyAI/minds14/resolve/{REVISION}/data/MInDS-14.zip"
FIRST, LAST, TOTAL = 261, 469793, 471355396
RANGE_SHA = "7a0811c503723ffee2c8e268685dd1b1866ae822593b1b3535dd4a9fb0a2401d"
TEXT_SHA = "4aa76a05fa8a8aeb1301e7dd8148031e7948516a82b9e990409c46bd0fff9316"
FILE = "transcripts.range"
# SHA-256 of decimal source IDs that collide with earlier datasets after deduplication.
# The optional audit regenerates this mask from pinned sources. No transcript is hashed here.
PRIOR = frozenset({
    "05b68f8f80d45137ec15579cdf91c560b0acaf4ad71a7d5a5352bcee36a3bb81",
    "3485da2e4aaa4c692d04e570406af48b512f13137ab9e57718753a7a9f7b6e1c",
    "4d939723aee58df1d4cc07dc421ca4128d8c69edfcb8f236d1eb961bc440a81d",
    "5c0b1ae7ef3b0e1552cd215596a4449a8bcd5d060f18511da8e63b87f67c11f6",
    "815106adc7256d3f3e3c853e5c8e72fb1c3ae3a5e7ac126a90247ca78eb17a71",
    "8cfecd937a9328ecb71d3c08e5dd312058ca7d75171e7ba6e3af7573e210cd6c",
    "a2258ffaf9a1490a7a7a01c282b1fe03224a2952b119c3f32b1de4739407cd58",
    "aaa635313e40478b612d05958cfc10a9f44932746c2acb5a92031baee1dba2e4",
    "acec32b9a99f846cf042c33819d341da0e15c5f53871575274f055f23d37b365",
    "b18a5e6b50af3073f63ac2c4ee837a7c9c6f06d7e91206980283509e3738311e",
    "c838df5335c1eba2532f32090cd555d17c9e218289d99ecaf55525d7b199aa88",
    "daab3aa68185b677bd3c8d63f12e48eacb0851d98d635137e531fd579a452486",
    "eeafcf2e9d8037ab51da8788043fdd0829500b7d8cc36aeb4503128b8a864cc5",
    "f42af67553a06d18888dfabf654af703ccd8f8db7067937d44a8b05ee61adba8",
})
LOCK = {
    "fit": (3798, "438853216207effdda6a602f2354de069ed0af55081784c8b58975cb48dc95ef"),
    "tune": (1139, "4993856ac0718259fe87841821a1957154b601fb9d5afa54ebff7c67200881e3"),
    "hold": (2658, "b7b8d3f8168981e10226880bcfd2695e4827b14ce2b1c6decaed03f67eaec9c3"),
}


def sha(value):
    return hashlib.sha256(value).hexdigest()


def text_zip(part):
    if len(part) != LAST - FIRST + 1 or sha(part) != RANGE_SHA:
        raise ValueError("Unexpected transcript range")
    # These offsets refer to the pinned ZIP's two local file headers.
    # No external archive paths are extracted or executed.
    content = zlib.decompress(part[79:79 + 468902], -15)
    notice = zlib.decompress(part[469238 + 81:469238 + 81 + 198], -15)
    if sha(content) != TEXT_SHA or b"creativecommons.org/licenses/by-nc-sa/4.0" not in notice:
        raise ValueError("Unexpected MInDS text archive or license")
    return content


def prepare(root):
    path = Path(root) / FILE
    if path.exists():
        text_zip(path.read_bytes())
        return
    headers = {"Range": f"bytes={FIRST}-{LAST}", "Accept-Encoding": "identity"}
    with urlopen(Request(URL, headers=headers), timeout=60) as response:
        size = f"bytes {FIRST}-{LAST}/{TOTAL}"
        if response.status != 206 or response.headers.get("Content-Range") != size:
            raise ValueError("Server did not honor text-only range request")
        part = response.read(LAST - FIRST + 2)
    text_zip(part)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(part)


def rows(root):
    """Only text_asr enters Entry.text. Use a repeated recording prefix only for grouping."""
    data = text_zip((Path(root) / FILE).read_bytes())
    raw, recordings, groups = [], {}, {}
    with ZipFile(io.BytesIO(data)) as archive:
        names = sorted(k for k in archive.namelist() if re.fullmatch(r"[a-z]{2}-[A-Z]{2}\.csv", k))
        for region, name in enumerate(names):
            with archive.open(name) as file:
                for record in csv.DictReader(io.TextIOWrapper(file, "utf-8-sig", newline="")):
                    source = len(raw)
                    match = re.search(r"(CA[0-9a-f]{32})_\d+\.wav$", record["filepath"])
                    groups[source] = recordings.setdefault(match[1], source) if match else source
                    raw.append((source, region, record["text_asr"], record["intent"]))
    labels = sorted({r[3] for r in raw})
    locales = [name[:-4] for name in names]
    if len(raw) != 8168 or len(labels) != 14 or len(set(locales)) != 14:
        raise ValueError("Unexpected MInDS-14 schema")
    index = {label: i for i, label in enumerate(labels)}
    return labels, locales, [Entry(i, r, text, index[y]) for i, r, text, y in raw], groups


def unique(data):
    keys = [normalized(r.text) for r in data]
    counts = Counter(keys)
    return [r for r, k in zip(data, keys, strict=True) if k and counts[k] == 1]


def rank(role, key):
    return sha(f"minds14-v1/{role}/{key}".encode())


def quota(counts, percent):
    """Largest-remainder allocation over locale/intent strata with fixed tie ordering."""
    result = {k: n * percent // 100 for k, n in counts.items()}
    total = (sum(counts.values()) * percent + 50) // 100
    order = sorted(counts, key=lambda k: (-(counts[k] * percent % 100), rank(percent, k)))
    for key in order[:total - sum(result.values())]:
        result[key] += 1
    return result


def partition(data, groups):
    by_group = defaultdict(list)
    for item in data:
        by_group[groups[item.source]].append(item)
    cells = defaultdict(list)
    for key, group in by_group.items():
        strata = {(r.region, r.label) for r in group}
        if len(strata) != 1:
            raise ValueError("A recording spans several strata")
        cells[strata.pop()].append(key)
    counts = Counter((r.region, r.label) for r in data)
    hold, tune = quota(counts, 35), quota(counts, 15)
    parts = {"fit": [], "tune": [], "hold": []}
    for cell, keys in cells.items():
        remaining = sorted(keys, key=lambda k: rank("recording", k))
        for stage, wanted in (("hold", hold[cell]), ("tune", tune[cell])):
            deferred = []
            for key in remaining:
                group = by_group[key]
                if len(group) <= wanted:
                    parts[stage].extend(group)
                    wanted -= len(group)
                else:
                    deferred.append(key)
            if wanted:
                raise ValueError("Cannot fill a stratum without splitting a recording")
            remaining = deferred
        for key in remaining:
            parts["fit"].extend(by_group[key])
    for stage, subset in parts.items():
        subset.sort(key=lambda r: rank(stage, r.source))
    return parts


def summary(parts):
    return {k: (len(records), fingerprint(records)) for k, records in parts.items()}


def load(root):
    """Return sorted intent names, locale codes, and fit/tune/hold lists of scope.data.Entry."""
    labels, locales, data, groups = rows(root)
    keep = [r for r in unique(data) if sha(str(r.source).encode()) not in PRIOR]
    parts = partition(keep, groups)
    if summary(parts) != LOCK:
        raise ValueError("MInDS split or record order changed")
    return labels, locales, parts


def audit(root, assets, hint):
    """Reconstruct the prior corpus screen using all partitions of each earlier dataset."""
    from replication.data import ARCHIVE, CHECKSUM
    from transfercase.data import _source

    _, _, data, _ = rows(root)
    valid = unique(data)
    lookup = {normalized(r.text): r.source for r in valid}
    prior = prior_texts(assets)
    for part in ("train", "test"):
        prior.update(r.key for r in _source(hint, part))
    if digest(assets / ARCHIVE) != CHECKSUM:
        raise ValueError("Unexpected MASSIVE archive")
    locales = set()
    with tarfile.open(assets / ARCHIVE, "r|gz") as archive:
        for entry in archive:
            if entry.name.endswith(".jsonl") and entry.isfile():
                locales.add(entry.name)
                with archive.extractfile(entry) as file:
                    for line in file:
                        k = normalized(json.loads(line)["utt"])
                        if k in lookup:
                            prior.add(k)
    screen = {sha(str(i).encode()) for text, i in lookup.items() if text in prior}
    if len(locales) != 51 or screen != PRIOR:
        raise ValueError("Prior-data overlap audit failed")
    print("Prior matches after deduplication", len(screen))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("prepare", "check", "audit"))
    cli.add_argument("--root", type=Path, default=Path("cache/minds"))
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--hint", type=Path, default=Path("cache/transfercase"))
    args = cli.parse_args()
    if args.mode == "prepare":
        prepare(args.root)
    if args.mode == "audit":
        audit(args.root, args.assets, args.hint)
    names, codes, batches = load(args.root)
    print(json.dumps(summary(batches), indent=2))
