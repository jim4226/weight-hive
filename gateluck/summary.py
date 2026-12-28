"""Replay the gate record and analyze aggregate counts. Standard library only."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from statistics import fmean

from probation import stats
from prospect import plan, tasks

MODELS = ("qwen", "smol", "large")
FIXED = {"p25": 1, "p50": 2, "p75": 3}
GATES = ("adaptive", *FIXED)
NAMES = ("probation", *GATES)
RUNS = tuple(plan.runs())
PUBLIC = Path("results/gateluck")
SPEC = PUBLIC / "protocol.json"
LOCK = PUBLIC / "commitment.json"
RELEASE = PUBLIC / "release.json"
OUT = Path("runs/gateluck")
BASE = Path("results/probation")
VERSION = "gateluck-1"
FIELDS = ("panel", "first", "end", "cap", "parent")


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def protocol():
    files = [
        Path("gateluck") / name
        for name in ("__init__.py", "plan.md", "run.py", "grade.py", "summary.py")
    ]
    return tasks.serialize(
        {
            "version": VERSION,
            "models": MODELS,
            "policies": NAMES,
            "schedule": tasks.hashed(RUNS),
            "probation": sha(BASE / "protocol.json"),
            "files": {p.as_posix(): sha(p) for p in files},
        }
    )


def stamp(protocol_id, model, reference):
    return tasks.hashed([VERSION, protocol_id, model, reference])


def admit(tag, fold, seed, j, t, positive, earlier):
    """One common uniform per offer index, with an exact rational comparison."""
    num, den = (positive + 1, earlier + 2) if tag == "adaptive" else (FIXED[tag], 4)
    draw = int(plan.code(VERSION, fold, seed, j, t), 16)
    return draw * den < num * (1 << 256)


def account(tag, spec, record):
    """Uppercase A/R means the pending probe won, independent of admission."""
    fold, seed, j, _, order = spec
    if tag not in NAMES or not isinstance(record, str) or len(record) != len(order):
        raise ValueError("Invalid admission record")
    positive = earlier = 0
    for t, code in enumerate(record):
        if code in "kf":
            continue
        if t == len(order) - 1:
            if code != "p":
                raise ValueError("Last offer cannot be tested")
            continue
        if code not in "AaRr":
            raise ValueError("Invalid resolved gate")
        allowed = (
            code.isupper()
            if tag == "probation"
            else admit(tag, fold, seed, j, t, positive, earlier)
        )
        if (code in "Aa") != allowed:
            raise ValueError("Admission disagrees with prior history")
        positive += int(code.isupper())
        earlier += 1
    kept = record.count("k")
    shared = record.lower().count("a")
    return {
        "kept": kept,
        "shared": shared,
        "saved": len(order) - kept - shared,
        "eligible": earlier,
        "positive": positive,
        "pending": record.count("p"),
    }


def readings(counts, sizes):
    if set(counts) != set(FIELDS):
        raise ValueError("Wrong evaluation fields")
    table = {}
    for field in FIELDS:
        visits = 16 if field == "panel" else 64
        rows = counts[field] if field == "panel" else [counts[field]]
        if len(rows) != (len(plan.CHECKS) if field == "panel" else 1):
            raise ValueError("Missing checkpoint")
        vectors = []
        for row in rows:
            if len(row) != len(sizes) or any(
                type(n) is not int or not 0 <= n <= visits * w for n, w in zip(row, sizes)
            ):
                raise ValueError("Invalid correct count")
            vectors.append([100.0 * n / (visits * w) for n, w in zip(row, sizes) if w])
        table[field] = vectors if field == "panel" else vectors[0]
    table["new"] = table["panel"][-1]
    return table


def scores(raw):
    sizes = raw["sizes"]
    if (
        len(sizes) != len(plan.STUDY)
        or not any(sizes)
        or any(type(n) is not int or (n and (not 16 <= n <= 32 or n % 2)) for n in sizes)
    ):
        raise ValueError("Invalid evaluation widths")
    if any(set(raw[k]) != set(NAMES) for k in ("counts", "records")):
        raise ValueError("Wrong policies")
    results, table, contrasts = {}, {}, {}
    for tag in NAMES:
        accounts = [
            account(tag, spec, record)
            for spec, record in zip(RUNS, raw["records"][tag], strict=True)
        ]
        totals = {key: sum(a[key] for a in accounts) for key in accounts[0]}
        vec = readings(raw["counts"][tag], sizes)
        table[tag] = vec
        if vec["panel"][0] != table["probation"]["panel"][0]:
            raise ValueError("Changed starting model")
        results[tag] = dict(
            panel=[fmean(v) for v in vec["panel"]],
            **{k: fmean(vec[k]) for k in ("first", "end", "cap", "parent")},
            **totals,
            shared_per_run=totals["shared"] / len(RUNS),
            saved_per_run=totals["saved"] / len(RUNS),
        )
        if tag != "probation":
            contrasts["probation-" + tag] = {
                k: stats.contrast(table["probation"][k], vec[k])
                for k in ("new", "end", "first", "cap", "parent")
            }
    return stats.clean({"results": results, "contrasts": contrasts})


def release(folder):
    return tasks.serialize(
        {
            "commitment": sha(LOCK),
            "files": {
                (PUBLIC / name).as_posix(): sha(folder / name)
                for model in MODELS
                for name in (model + "-counts.json", model + "-summary.json")
            },
        }
    )
