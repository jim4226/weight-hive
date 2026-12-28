"""Replay public paired dialogue summaries. Raw responses stay off the public branch."""

from __future__ import annotations

import json
import math
import runpy
import sys
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = "81fd1708fb9057d106400aa00f018e7dc58d6cdc81b43f6d0cf2898e83814dc8"
PRIOR = "e6a7a9a083309f12731945b17334ba199ee6db80bf4061b1676331271d8fe6f8"
VERSION = "WH-paired-1"
MODELS = ("qwen", "large")
PUBLIC = "results/paired/"
FILES = {
    "__init__.py",
    "data.py",
    "decode.py",
    "run.py",
    "report.py",
    "grade.py",
    "inputs.json",
    "anchors.json",
    "plan.md",
}


def validate(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(name, digest=None):
    file = ROOT / name
    validate(file.is_file() and file.resolve() == file, "Invalid path " + name)
    data = file.read_bytes()
    if digest is not None:
        validate(sha256(data).hexdigest() == digest, "Changed file " + name)
    return json.loads(data)


def digest(value):
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def physical_counts(rows, domains, old):
    validate(set(rows) == set(domains), "Missing or extra direct check")
    totals = [0, 0, 0]
    for name, reports in rows.items():
        f = old.index(name) % 4 if name in old else 0
        ids = {"base", *(f"{f}-0-{arm}" for arm in ("checked", "count", "share"))}
        validate(set(reports) == ids, "Wrong physical selection")
        for row in reports.values():
            n, miss, changed = row
            validate(
                all(type(v) is int for v in row)
                and 4 <= n <= 64
                and 0 <= changed <= min(miss, 4)
                and miss <= n
                and bool(changed) == bool(miss),
                "Invalid physical counts",
            )
            totals = [a + b for a, b in zip(totals, row, strict=True)]
    return totals


def double_check(records, held):
    # Recompute the primary mean from counts directly, without the domain sums.
    rows = [r["arms"] for r in records if r["domain"] in held]
    validate(len(rows) == 60, "Wrong held rows")
    gains = sum(a["checked"][7] for a in rows)
    losses = sum(a["checked"][8] for a in rows)
    primary = round(100 * (gains - losses) / (60 * 16), 5)
    validate(math.isfinite(primary), "Unexpected primary effect")
    return primary


def verify():
    prior = read("results/fieldtest/release.json", PRIOR)["files"]
    old = read("fieldtest/inputs.json", prior["fieldtest/inputs.json"])["domains"]
    lock = "results/fieldtest/protocol.json"
    read(lock, prior[lock])
    release = read(PUBLIC + "release.json", PIN)
    files = release["files"]
    sources = {"paired/" + k for k in FILES}
    outputs = {PUBLIC + k + ".json" for k in (*MODELS, "protocol", "commitment")}
    validate(
        release["version"] == VERSION and set(files) == sources | outputs,
        "Wrong release",
    )
    objects = {}
    for name, h in files.items():
        validate(digest(h), "Unexpected digest")
        if name.endswith(".json"):
            objects[name] = read(name, h)
        else:
            p = ROOT / name
            validate(
                p.resolve() == p and sha256(p.read_bytes()).hexdigest() == h,
                "Source drift",
            )
    spec = objects[PUBLIC + "protocol.json"]
    seal = objects[PUBLIC + "commitment.json"]
    validate(
        spec
        == {
            "version": VERSION,
            "prior": prior[lock],
            "files": {k: files[k] for k in sources},
        },
        "Protocol mismatch",
    )
    validate(
        seal["version"] == VERSION
        and seal["protocol"] == files[PUBLIC + "protocol.json"],
        "Seal mismatch",
    )
    validate(set(seal["files"]) == set(MODELS), "Missing checkpoint")
    inputs = objects["paired/inputs.json"]
    validate(
        inputs["fieldtest"] == prior["fieldtest/inputs.json"], "Earlier cohort mismatch"
    )
    names = inputs["domains"]
    validate(
        set(names) - set(old) == {"Alarm", "Calendar", "Homes"}
        and set(old) - set(names) == {"Travel"},
        "Domains differ",
    )
    validate(
        inputs["pairs"] == 288
        and inputs["pairs_per_domain"] == 16
        and inputs["both_multitoken"] == 242
        and inputs["both_single_token"] == 0
        and sum(inputs["target_tokens"].values()) == 576
        and inputs["target_tokens"]["1"] == 46,
        "Wrong counts",
    )
    endpoint = objects["paired/anchors.json"]
    tags = {
        f"{f}-{s}-{arm}"
        for f in range(4)
        for s in range(4)
        for arm in ("checked", "count", "share")
    }
    validate(set(endpoint) == set(MODELS), "Missing anchors")
    summarize = runpy.run_path(str(ROOT / "paired/report.py"))["summarize"]
    for model in MODELS:
        validate(
            set(endpoint[model]) == tags and all(map(digest, endpoint[model].values())),
            "Anchor drift",
        )
        hashes = seal["files"][model]
        validate(
            len(hashes) == len(names) and all(map(digest, hashes)), "Missing forecasts"
        )
        result = objects[PUBLIC + model + ".json"]
        n, miss, replies = physical_counts(result["physical"], names, old)
        records = result["records"]
        rebuilt = summarize(records, old, names)
        validate(
            json.dumps(rebuilt, sort_keys=True, allow_nan=False)
            == json.dumps(result["summary"], sort_keys=True, allow_nan=False),
            "Different summary",
        )
        primary = double_check(records, set(old) & set(names))
        validate(
            rebuilt["held"]["strict_both"]["checked_vs_base"]["delta"] == primary,
            "Mismatched gain-loss accounting",
        )
        print(
            model,
            "both correct vs frozen, points",
            primary,
            "installed disagreements",
            miss,
            "of",
            n,
            "tokens,",
            replies,
            "of 288 replies",
        )


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    verify()
    print(
        "Verified 108 domain and history pairs per model. Raw answers and forward passes remain local."
    )
