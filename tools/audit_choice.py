"""Independently replay tool selection and score recorded answers using only the stdlib."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CASES, FALLBACK = 1024, 16
SCORES = [f"s{i}" for i in range(FALLBACK + 1)]
METHODS = "caller raw0 raw1 cal0 cal1 average agree checked unedited".split()
COUNTS = "correct calls fixed broken contains repairable outside".split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "Duplicate JSON key")
    return data


def records(path, fields, *, extra=False):
    with path.open(encoding="utf8", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        require(
            len(set(header)) == len(header)
            and set(fields) <= set(header)
            and (extra or len(fields) == len(header)),
            f"{path.name} columns",
        )
        for i, cells in enumerate(reader, 2):
            require(len(cells) == len(header), f"{path.name} line {i} width")
            row = dict(zip(header, cells))
            yield {k: float(row[k]) if k in SCORES else int(row[k]) for k in fields}


def read_pairs(path):
    pairs = {}
    for t in records(path, ("slot", "first", "second"), extra=True):
        slot, pair = t["slot"], (t["first"], t["second"])
        require(0 <= slot < FALLBACK and slot not in pairs, f"Invalid slot {slot}")
        require(0 <= pair[0] < pair[1] < 76 and pair not in pairs.values(), f"Invalid pair {pair}")
        pairs[slot] = pair
    require(len(pairs) == FALLBACK, "Incomplete tool bank")
    return pairs


def read_rows(path):
    spec = json.loads((ROOT / "choice/holdout.json").read_bytes(), object_pairs_hook=unique)
    ids = spec["rows"]
    require(
        spec["seed"] == 610227
        and spec["count"] == len(ids) == CASES
        and all(type(i) is int and i >= 0 for i in ids)
        and len(set(ids)) == CASES,
        "Invalid holdout",
    )
    rows = list(records(path, "row target caller runner memory".split()))
    require([r["row"] for r in rows] == ids, "Holdout row order differs")
    targets = ",".join(str(r["target"]) for r in rows).encode("ascii")
    require(hashlib.sha256(targets).hexdigest() == spec["target_sha256"], "Target order differs")
    for r in rows:
        require(
            r["caller"] != r["runner"]
            and all(0 <= r[k] < 76 for k in ("caller", "runner", "memory", "target")),
            f"Row {r['row']} labels",
        )
    return rows


def read_scores(path, ids):
    scores = {}
    for r in records(path, ["order", "row", *SCORES]):
        key = r["order"], r["row"]
        require(key not in scores, f"Duplicate logits {key}")
        scores[key] = [r[k] for k in SCORES]
    require(scores.keys() == {(o, i) for o in (0, 1) for i in [-1, *ids]}, "Wrong logits coverage")
    return scores


def read_calls(path, pairs):
    calls = {}
    for r in records(path, "row slot unedited edited".split()):
        key = r["row"], r["slot"]
        require(key not in calls, f"Duplicate call {key}")
        pair = pairs.get(r["slot"], ())
        require(r["unedited"] in pair and r["edited"] in pair, f"Call {key} outside pair")
        calls[key] = r
    return calls


def pick(values):
    require(all(map(math.isfinite, values)), "Nonfinite score")
    return max(range(FALLBACK + 1), key=values.__getitem__)


def select(row, scores, pairs):
    # Logits already use canonical order. Python max keeps the first tied index.
    raw = [scores[o, row["row"]] for o in (0, 1)]
    adjusted = [[v - b for v, b in zip(raw[o], scores[o, -1])] for o in (0, 1)]
    a, b = map(pick, adjusted)
    average = pick([x + y for x, y in zip(*adjusted)])
    agree = a if a == b else FALLBACK
    pair = tuple(sorted((row["caller"], row["runner"])))
    allow = pairs.get(agree) == pair and row["memory"] == row["runner"]
    return dict(
        caller=FALLBACK,
        raw0=pick(raw[0]),
        raw1=pick(raw[1]),
        cal0=a,
        cal1=b,
        average=average,
        agree=agree,
        checked=agree if allow else FALLBACK,
        unedited=agree,
    )


def recount(rows, scores, pairs, calls):
    used = set()
    labels = {label for pair in pairs.values() for label in pair}
    methods = {m: dict.fromkeys(COUNTS, 0) for m in METHODS}
    raw = calibrated = covered = 0
    for r in rows:
        chosen = select(r, scores, pairs)
        raw += chosen["raw0"] == chosen["raw1"]
        calibrated += chosen["cal0"] == chosen["cal1"]
        target, caller = r["target"], r["caller"]
        covered += target in labels
        for name, slot in chosen.items():
            tally = methods[name]
            answer = caller
            if slot != FALLBACK:
                key = r["row"], slot
                require(key in calls, f"Missing call {key}")
                used.add(key)
                answer = calls[key]["unedited" if name == "unedited" else "edited"]
                tally["calls"] += 1
                tally["contains"] += target in pairs[slot]
                tally["repairable"] += target in pairs[slot] and caller != target
                tally["outside"] += target not in labels
            tally["correct"] += answer == target
            tally["fixed"] += answer == target and caller != target
            tally["broken"] += answer != target and caller == target
    require(used == calls.keys(), "Unexpected call")
    correct = {p: counts["correct"] for p, counts in methods.items()}
    passed = correct["agree"] >= correct["caller"] + 11 and correct["agree"] > max(
        correct["checked"], correct["unedited"]
    )
    return dict(
        cases=len(rows),
        covered=covered,
        raw_agreement=raw,
        cal_agreement=calibrated,
        passed=passed,
        methods=methods,
    )


def match(actual, expected, name="summary"):
    if type(expected) is dict:
        require(type(actual) is dict and actual.keys() == expected.keys(), f"{name} fields")
        for key, value in expected.items():
            match(actual[key], value, f"{name}.{key}")
    else:
        require(type(actual) is type(expected) and actual == expected, f"{name} expected {expected}")


def verify(root):
    base = root / "choice"
    pairs = read_pairs(root / "oncall/tools.csv")
    rows = read_rows(base / "predictions.csv")
    scores = read_scores(base / "logits.csv", [r["row"] for r in rows])
    expected = recount(rows, scores, pairs, read_calls(base / "calls.csv", pairs))
    summary = json.loads((base / "summary.json").read_bytes(), object_pairs_hook=unique)
    match({k: summary[k] for k in expected}, expected)
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    try:
        result = verify(cli.parse_args().results)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, csv.Error) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print(
        f"Verified {result['cases']} requests and {result['methods']['agree']['calls']} "
        f"agreement calls. Specialist gain criterion met? {'Yes' if result['passed'] else 'No'}."
    )
