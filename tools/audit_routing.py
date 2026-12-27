"""Audit the recorded Banking77 calls with Python's standard library.

Each correct answer is worth 100 units, so random-search vote counts and paired
wins can be checked with integers. Interval endpoints are independently sampled.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from random import Random
from statistics import quantiles

TOOLS, PER_CLASS, VOTES = 38, 16, 100
TOTAL = 2 * TOOLS * PER_CLASS
METHODS = "raw old center writer blind correction nearest random".split()
QUESTIONS = {
    "call_vs_caller": ("routed_writer", "caller"),
    "call_vs_center": ("routed_writer", "routed_center"),
    "write_vs_center": ("given_writer", "given_center"),
    "write_vs_random": ("given_writer", "given_random"),
    "show_adjusted": ("given_writer", "given_blind"),
    "center_vs_raw": ("given_center", "given_raw"),
    "call_vs_nearest": ("routed_writer", "routed_nearest"),
    "call_vs_random": ("routed_writer", "routed_random"),
}
# Comma-separated, in holdout.json order. IDs and targets were fixed before scoring.
ID_HASH = "00969ed62ab6f22d3c186998f5f845c45f2e17cbf0f51f93c3a7b320a3b3188d"
LABEL_HASH = "a78535a673206aa508cde450f5898eb5fd8e89561d11fbf15d0389dd476f3d30"


def check(condition, name):
    if not condition:
        raise ValueError(name)


def compare(record, expected, name):
    check(type(record) is dict and record.keys() == expected.keys(), f"{name} fields differ")
    for field, value in expected.items():
        actual = record[field]
        if isinstance(value, dict):
            compare(actual, value, name + "." + field)
            continue
        if type(value) is float:
            ok = type(actual) in (int, float) and abs(actual - value) < 1e-12
        else:
            ok = type(actual) is type(value) and actual == value
        check(ok, f"{name}.{field} expected {value}, got {actual}")


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), "Duplicate JSON field")
    return obj


def table(path, fields, count):
    rows = []
    with path.open(encoding="utf8", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, [])
        check(len(header) == len(fields) and set(header) == set(fields), f"{path.name} columns")
        for i, cells in enumerate(reader, 2):
            check(len(cells) == len(header), f"{path.name} line {i} length")
            rows.append({k: float(v) if k in ("threshold", "live_error") else int(v)
                         for k, v in zip(header, cells)})
    check(len(rows) == count, f"{path.name} row count")
    return rows


def read_tools(folder):
    fields = "tool threshold live_error calls extra accepted blind_accepted".split()
    fields += [f"{p}_{i}" for p in ("writer", "blind") for i in range(3)]
    tools = table(folder / "tools.csv", fields, TOOLS)
    for j, tool in enumerate(tools):
        check(tool["tool"] == j and math.isfinite(tool["threshold"]), f"Tool {j} ID or threshold")
        check(0 <= tool["live_error"] < .02, f"Tool {j} live error")
        check(tool["blind_0"] == tool["writer_0"], f"Tool {j} starting gate")
        for p, key in (("writer", "accepted"), ("blind", "blind_accepted")):
            a, b, c = (tool[f"{p}_{i}"] for i in range(3))
            check(0 <= a <= b <= c <= 24 and tool[key] == int(c > a), f"Tool {j} {p} gate")
    return tools


def credit(r, mode, pair, tools):
    """Return credit local to one pair. The caller zeros it for every misroute."""
    choices = {p: r[mode + "_" + p] for p in METHODS}
    votes = choices.pop("random")
    check(0 <= votes <= VOTES, f"Row {r['row']} random votes")
    check(all(v // 2 == pair for v in choices.values()), f"Row {r['row']} {mode} outside pair")
    tool = tools[pair]
    center = choices["center"]
    change = center - choices["raw"]
    check(not change or change * tool["threshold"] < 0, f"Row {r['row']} threshold sign")
    for p, key in (("writer", "accepted"), ("blind", "blind_accepted")):
        check(tool[key] or choices[p] == center, f"Row {r['row']} unedited {p} changed choice")
    right = {p: VOTES * (v == r["target"]) for p, v in choices.items()}
    right["random"] = votes if r["target"] % 2 else VOTES - votes
    return right


def contrasts(counts, reports):
    rng = Random(61227)
    draws = [rng.choices(range(TOOLS), k=TOOLS) for _ in range(10000)]
    outcomes = {}
    check(reports.keys() == QUESTIONS.keys(), "Comparison list differs")
    for key, (a, b) in QUESTIONS.items():
        delta = [counts[a][i] - counts[b][i] for i in range(TOOLS)]
        gap = sum(delta) / (TOTAL * VOTES)
        wins = sum(d > 0 for d in delta)
        # Random and NumPy have different streams. Allow 1 pp for endpoints only.
        samples = (sum(map(delta.__getitem__, ids)) / (TOTAL * VOTES) for ids in draws)
        q = quantiles(samples, n=40, method="inclusive")
        data = reports[key].copy()
        lo, hi = data.pop("interval")
        check(type(lo) in (int, float) and type(hi) in (int, float) and -1 <= lo <= hi <= 1
              and abs(q[0]-lo) <= .01 and abs(q[-1]-hi) <= .01, f"{key} interval")
        outcomes[key] = gap >= .02 and wins >= 20 and lo > 1e-12
        compare(data, dict(difference=gap, wins=wins, losses=sum(d < 0 for d in delta),
                           passes=outcomes[key]), key)
    return outcomes


def verify(root):
    folder = root / "routing"
    report = json.loads((folder / "summary.json").read_bytes(), object_pairs_hook=unique)
    tools = read_tools(folder)
    fields = [s + "_" + p for s in ("given", "routed") for p in METHODS]
    rows = table(folder / "predictions.csv", ["row", "target", "caller", "memory"] + fields, TOTAL)
    for field, expected in (("row", ID_HASH), ("target", LABEL_HASH)):
        raw = ",".join(str(r[field]) for r in rows).encode()
        check(hashlib.sha256(raw).hexdigest() == expected, f"Locked {field} order differs")
    check(Counter(r["target"] for r in rows) == dict.fromkeys(range(2*TOOLS), PER_CLASS), "Label counts")

    counts = {m: [0]*TOOLS for m in ["caller", "memory"] + fields}
    calls, extra = Counter(), Counter()
    fixed = broken = 0
    for r in rows:
        target, caller = r["target"], r["caller"]
        truth, route = target // 2, caller // 2
        for k in ("caller", "memory"):
            check(0 <= r[k] < 2*TOOLS, f"Row {r['row']} invalid {k}")
            counts[k][truth] += VOTES * (r[k] == target)
        calls[route] += 1
        given = credit(r, "given", truth, tools)
        actual = credit(r, "routed", route, tools)
        if route == truth:
            check(given == actual, f"Row {r['row']} different answers on the same route")
        else:
            extra[truth] += 1
            # A random B vote is local to the selected pair and earns no credit here.
            actual["random"] = 0
            check(not any(actual.values()), f"Row {r['row']} wrong route earned credit")
        for p in METHODS:
            counts["given_" + p][truth] += given[p]
            counts["routed_" + p][truth] += actual[p]
        fixed += caller != target and r["routed_writer"] == target
        broken += caller == target and r["routed_writer"] != target

    for j, t in enumerate(tools):
        check((t["calls"], t["extra"]) == (calls[j], extra[j]), f"Tool {j} call counts")
    hits = TOTAL - sum(extra.values())
    check(hits > 0, "No correct routes")
    passed = contrasts(counts, report.pop("comparisons"))
    env = report.pop("environment")
    check(env["model"] == "7ae557604adf67be50417f59c2c2f167def9a775"
          and env["dataset"] == "57ec275d8078af65b7731c2a98be812d844a6d6b"
          and env["dtype"] == "float32" and env["batch"] == 16, "Run configuration")
    expected = dict(
        cases=TOTAL, routed_correctly=hits, extra_diagnostic_calls=TOTAL-hits,
        accuracy={k: sum(v)/(TOTAL*VOTES) for k, v in counts.items()},
        within_route={p: sum(counts["routed_"+p])/(hits*VOTES) for p in METHODS},
        fixed=fixed, broken=broken, max_margin_error=max(t["live_error"] for t in tools),
        accepted_tools=sum(t["accepted"] for t in tools),
        blind_tools=sum(t["blind_accepted"] for t in tools),
        deployment=passed["call_vs_caller"] and passed["call_vs_center"],
        numerical=passed["write_vs_center"] and passed["write_vs_random"])
    compare(report, expected, "summary")
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    try:
        result = verify(cli.parse_args().results)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        cli.exit(1, f"Audit failed: {error}\n")
    print(f"Verified {TOTAL} calls and {result['extra_diagnostic_calls']} extra diagnostics.")
    print("Deployment", result["deployment"], "| Numerical edits", result["numerical"])
    print("Bootstrap bounds checked within 1 pp. Decisions use the published lower bound.")
