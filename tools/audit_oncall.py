"""Replay the published calls. Model outputs and restoration flags are recorded evidence."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOTAL, VOTES = 2048, 100
# SHA-256 of comma-separated numeric IDs in the locked stream and original split.
ROW_HASH = "30d6c7507731a94721de8804a83a1088cbb1b7579b8d25480639bc0de84a50dc"
LABEL_HASH = "28c114c2e87a1f4fa82d268efc917082e828e3249ab9d63be06a4f95e095f440"
PREDICTIONS = "row target caller runner memory slot center writer random"
TOOLS = "slot first second born uses checked edits max_error"
SECOND = ("center", "writer", "random")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON field")
    return obj


def table(path, fields):
    with path.open(encoding="utf8", newline="") as f:
        reader = csv.reader(f, strict=True)
        header = next(reader, [])
        require(sorted(header) == sorted(fields.split()), f"{path.name} columns")
        rows = []
        for line, cells in enumerate(reader, 2):
            require(len(cells) == len(header), f"{path.name} line {line} width")
            rows.append({k: float(v) if k == "max_error" else int(v) for k, v in zip(header, cells)})
        return rows


def match(actual, expected, name="summary"):
    if type(expected) is dict:
        require(type(actual) is dict and actual.keys() == expected.keys(), f"{name} fields")
        for key, value in expected.items():
            match(actual[key], value, f"{name}.{key}")
    elif type(expected) is float:
        require(type(actual) in (int, float) and abs(actual - expected) < 1e-12, name)
    else:
        require(type(actual) is type(expected) and actual == expected, name)


def passed(hits, cases):
    """Each correct answer earns 100 units, including fractional random credit."""
    primary = hits["writer_checked"]
    gain = primary - hits["caller"]
    return 100 * gain >= cases * VOTES and all(
        primary > hits[m] for m in ("switch", "center_checked", "random_checked")
    )


def recount(rows, tools):
    tools = sorted(tools, key=lambda t: t["slot"])
    for j, t in enumerate(tools):
        require(t["slot"] == j and 0 <= t["edits"] <= 8, f"Slot {j} ID or edits")
        require(t["checked"] == 1 and 0 <= t["max_error"] < 0.02, f"Slot {j} live check")
    visits, uses, slots = Counter(), Counter(), {}
    hits, fixed, broken, calls = Counter(), Counter(), Counter(), Counter()
    eligible = allowed = repairable = repairable_allowed = 0
    for n, r in enumerate(rows, 1):
        y, a, b, vote = (r[k] for k in ("target", "caller", "runner", "memory"))
        require(a != b and all(0 <= x < 76 for x in (a, b, y, vote)), f"Issue {n} labels")
        pair = tuple(sorted((a, b)))
        slot = slots.get(pair, -1)
        require(r["slot"] == slot, f"Issue {n} expected slot {slot}")
        live = slot >= 0
        allow = live and vote == b
        if live:
            uses[slot] += 1
            require(r["center"] in pair and r["writer"] in pair, f"Issue {n} outside pair")
            require(0 <= r["random"] <= VOTES, f"Issue {n} random votes")
            require(tools[slot]["edits"] or r["center"] == r["writer"], f"Issue {n} zero edits")
        else:
            require(all(r[p] == -1 for p in SECOND), f"Issue {n} premature answer")

        eligible += live
        allowed += allow
        repairable += live and y == b
        repairable_allowed += allow and y == b
        base = VOTES * (a == y)
        credit = dict(
            caller=base, memory=VOTES * (vote == y), switch=VOTES * ((b if allow else a) == y)
        )
        for p in SECOND:
            score = base
            if live:
                switches = r["random"] if p == "random" else VOTES * (r[p] == b)
                score = switches * (y == b) + (VOTES - switches) * (y == a)
            credit[p] = score
            credit[p + "_checked"] = score if allow else base
            calls[p] += live
            calls[p + "_checked"] += allow
        for p, score in credit.items():
            hits[p] += score
            fixed[p] += max(0, score - base)
            broken[p] += max(0, base - score)

        # Reserve only after the current answer. The first three visits cannot use it.
        visits[pair] += 1
        if visits[pair] == 3 and len(slots) < 16:
            j = len(slots)
            require(j < len(tools), f"Missing slot {j}")
            t = tools[j]
            require((t["first"], t["second"]) == pair and t["born"] == n, f"Slot {j} birth")
            slots[pair] = j

    require(len(tools) == len(slots), "Unexpected tool count")
    for j, t in enumerate(tools):
        require(t["uses"] == uses[j], f"Slot {j} uses")
    methods = {}
    for p, score in hits.items():
        avg = p.startswith("random")
        methods[p] = dict(
            accuracy=score / (len(rows) * VOTES),
            calls=calls[p],
            fixed=fixed[p] / VOTES if avg else fixed[p] // VOTES,
            broken=broken[p] / VOTES if avg else broken[p] // VOTES,
        )
    return dict(
        cases=len(rows),
        tools=len(slots),
        reused=len(uses),
        eligible=eligible,
        allowed=allowed,
        repairable=repairable,
        repairable_allowed=repairable_allowed,
        passed=passed(hits, len(rows)),
        methods=methods,
    )


def verify(root):
    folder = root / "oncall"
    rows = table(folder / "predictions.csv", PREDICTIONS)
    stream = json.loads((ROOT / "oncall/stream.json").read_bytes(), object_pairs_hook=unique)
    require(len(rows) == TOTAL, "Expected 2048 decisions")
    match(stream, dict(seed=121987, count=TOTAL, rows=[r["row"] for r in rows]), "stream")
    require(all(type(k) is int for k in stream["rows"]), "Expected integer row IDs")
    for key, known in (("row", ROW_HASH), ("target", LABEL_HASH)):
        values = ",".join(str(r[key]) for r in rows).encode()
        require(hashlib.sha256(values).hexdigest() == known, f"Locked {key} order differs")
    expected = recount(rows, table(folder / "tools.csv", TOOLS))
    recorded = json.loads((folder / "summary.json").read_bytes(), object_pairs_hook=unique)
    match({k: recorded[k] for k in expected}, expected)
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    try:
        report = verify(cli.parse_args().results)
    except (OSError, ValueError, KeyError, TypeError, OverflowError, csv.Error) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print(
        f"Verified {TOTAL} decisions, {report['tools']} tools, {report['eligible']} eligible "
        f"and {report['allowed']} allowed calls. Specialist gain criterion met? {'Yes' if report['passed'] else 'No'}."
    )
