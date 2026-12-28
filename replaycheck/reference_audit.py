"""Audit the secondary comparison using only integer records and the standard library."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean

from . import design as d, lock, verify
from .verify import require

NAMES = ("frozen", "private", "share", "count_original", "count_exposed")
FIELD = ("fitted", "reversed")
BUDGET = 8


def gz(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def ranked(scores):
    """A prefix of this order gives the contents of the streaming bank at capacity k."""
    return sorted(range(len(scores)), key=lambda t: (-scores[t], t))


def frontier(before, after, scores):
    """Return expected number correct times N for each budget and the realized ranked count."""
    if not len(before) == len(after) == len(scores) == d.N:
        raise ValueError("Invalid specialist series")
    first, last = sum(before), sum(after)
    value = first
    selected = [first]
    for t in ranked(scores):
        value += after[t] - before[t]
        selected.append(value)
    uniform = [(d.N - k) * first + k * last for k in range(d.N + 1)]
    return selected, uniform


def count_audit(spec, log, scored=None):
    f, s, j, panel, order = spec
    require(len(log["digest"]) == 64 and len(log["log"]) == 2, "Missing hash or branch")
    require(len(log["gain"]) == d.N and all(type(z) is int and abs(z) <= 32 for z in log["gain"]),
            "Invalid gain")
    branches = []
    for q, chain in enumerate(log["log"]):
        require(len(chain) == d.N, "Trace length")
        bank = set()
        for t, (row, i, priorities) in enumerate(zip(chain, order, verify.priority(f, s))):
            choices, _, _ = verify.inspect(row, None, priorities, bank, t, False)
            probe = (row[2] + row[4], row[3] + row[5], row[3] + row[4])
            require(row[0] == probe.index(max(probe)) and row[1] == choices[q], "Count gate")
            if row[1] == d.FORK:
                bank.add(i)
            if not t:
                require(log["gain"][0] == row[3] - row[2] + row[7] - row[6], "First gain")
        branches.append(len(bank))
    if scored:
        for branch, chain in enumerate(log["log"]):
            if all(row[1] != d.SHARE for row in chain):
                for i in panel:
                    require(scored[branch+3][j][i] == scored[0][j][i], "Untouched key changed")
    return branches


def read(root, m, sealed, primary, ungraded):
    rows = gz(root / (m + "-reference-decisions.json.gz"))
    expected = d.hashcode(
        primary["protocol"], m, d.digest("replaycheck/reference.py"), d.digest("replaycheck/play.py"),
        d.digest("replaycheck/BASELINES.md"), d.digest("replaycheck/tally.py"),
    )
    require(sealed["stamp"] == expected, "Changed reference policy")
    require(sha256(d.data(rows)).hexdigest() == sealed["digest"], "Changed reference log")
    require(len(rows) == len(list(d.runs())), "Missing reference decisions")
    if ungraded:
        for spec, rec in zip(d.runs(), rows):
            count_audit(spec, rec)
        return None
    scores = gz(root / (m + "-reference-counts.json.gz"))
    original = gz(root / (m + "-counts.json.gz"))
    require(len(scores) == len(original) == len(rows), "Missing counts")
    ledger, banks, curves = {}, [], []
    runs = {name: [] for name in NAMES}
    for spec, rec, marks, main in zip(d.runs(), rows, scores, original, strict=True):
        f, s, j, panel, order = spec
        require(len(marks) == 5 and all(len(z) == 2 and all(
            len(x) == d.FAMILIES and all(type(v) is int and 0 <= v <= d.TEST for v in x)
            for x in z) for z in marks), "Reference count range")
        banks.append(count_audit(spec, rec, marks))
        for i in panel:
            for b in (0, 1):
                require(marks[0][b][i] == marks[1][b][i], "Protected panel changed")
        for t, i in enumerate(order):
            item = (rec["gain"][t], *(marks[k][b][i] for k in (0, 1) for b in (0, 1)))
            require(ledger.setdefault((i, j), item) == item, "Independent fit changed with order")
            for path in main:
                task = path["tasks"][t]
                require((task[7], task[9]) == (marks[0][j][i], marks[0][1-j][i]), "Different base")
            if t == 0:
                require(main[0]["tasks"][0][1] == marks[1][j][i], "Different initial private fit")
        for k, name in enumerate(NAMES):
            this = [sum(marks[k][b][i] for i in order) for b in (j, 1-j)]
            this.append(sum(marks[k][j][i] - marks[0][j][i] for i in panel))
            runs[name].append(this)
        curves.append([
            frontier([marks[0][b][i] for i in order],
                     [marks[1][b][i] for i in order], rec["gain"])
            for b in (j, 1-j)
        ])
    require(len(ledger) == d.FAMILIES*2, "Missing specialist observations")
    return runs, banks, curves


def report(records):
    runs, banks, curves = records
    scale = 100 / (d.N*d.TEST)
    panel = 100 / (d.PANEL*d.TEST)
    result = {}
    for a, name in enumerate(NAMES):
        data = runs[name]
        cost = (0, d.N, 0)[a] if a < 3 else fmean(row[a-3] for row in banks)
        result[name] = dict(
            fitted=round(scale*fmean(row[0] for row in data), 6),
            reversed=round(scale*fmean(row[1] for row in data), 6),
            panel_change=round(panel*fmean(row[2] for row in data), 6),
            mean_specialists=round(cost, 6),
        )
    for i, field in enumerate(FIELD):
        result["curve_" + field] = [
            dict(k=k,
                 ranked=round(scale*fmean(c[i][0][k] for c in curves), 6),
                 uniform=round(scale*fmean(c[i][1][k] for c in curves)/d.N, 6),
                 difference=round(scale*fmean(d.N*c[i][0][k]-c[i][1][k] for c in curves)/d.N, 6))
            for k in range(d.N+1)
        ]
    return result


def results(root, ungraded=False):
    manifest = json.loads((root / "reference-commitment.json").read_bytes())
    primary = json.loads((root / "commitment.json").read_bytes()) if not ungraded else dict(
        protocol=lock.verify())
    require(primary["protocol"] == lock.verify(), "Primary study changed")
    require(manifest["methods"] == list(NAMES), "Wrong methods")
    return {m: read(root, m, manifest["models"][m], primary, ungraded) for m in d.MODELS}


def publish(root, write=False):
    res = results(root)
    out = dict(capacity=BUDGET, models={m: report(res[m]) for m in d.MODELS})
    dest = root / "references.json"
    payload = (json.dumps(out, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    if write and not dest.exists():
        with dest.open("xb") as f:
            f.write(payload)
    require(dest.read_bytes() == payload, "Reference summary changed")
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=d.OUT)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--ungraded", action="store_true")
    args = p.parse_args()
    if args.ungraded:
        results(args.root, True)
        print("Reference commitments verified")
    else:
        publish(args.root, args.write)
        print("All policies and 31 storage budgets verified")
