"""Standard-library auditor for the four post-result treatments."""

import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path

from . import design as d
from .verify import check_marks, require

NAMES = ("sample_keep", "sample_save", "full_keep", "full_save")
ARMS = len(NAMES)
P = 296 * 30


def read(root, name):
    raw = (root / name).read_bytes()
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def registry(root):
    proof = read(root, "fallback-commitment.json")
    old = read(root, "large-decisions.json.gz")
    reference = read(root, "commitment.json")["models"]["large"]["digest"]
    logs = read(root, "fallback-decisions.json.gz")
    require(sha256(d.data(old)).hexdigest() == reference == proof["original"], "Parent change")
    require(proof["model"] == "large", "Wrong model")
    require(proof["code"] == d.digest("replaycheck/branching.py"), "Code changed")
    require(proof["plan"] == d.digest("replaycheck/FALLBACK.md"), "Plan changed")
    require(sha256(d.data(logs)).hexdigest() == proof["digest"], "Changed interventions")
    require(len(old) == len(logs) == 296, "Incomplete archive")
    return old, logs


def validate(rows, index):
    """Derive the four actions independently from the decision record."""
    require(len(rows) == 30 and index in range(ARMS), "Incomplete history")
    require(all(len(r) == 12 and all(type(k) is int for k in r) for r in rows), "Row format")
    wide = index in (2, 3)
    redirect = index in (1, 3)
    protected = counters = 0
    samples = []
    options = Counter()
    for t, row in enumerate(rows):
        vote, act, a, b, c, e, start, stop, old, new, prior, proposed = row
        active = t - protected
        require(vote in range(3) and act in range(3), "Unrecognized action")
        require(all(0 <= i <= 16 for i in (a, b, c, e, start, stop, old, new)), "Range")
        if t == 0:
            require(c == e == old == new == 0, "Replay with no history")
        if not active:
            require(c == e and old == new, "Protected answers changed")
        expect = vote if stop > start else 0
        if expect == 1:
            require(0 <= min(prior, proposed) <= max(prior, proposed) <= 16*active,
                    "Invalid full counts")
            counters += 16*active if wide else 16*int(t > 0)
            veto = proposed < prior if wide else new < old
            if veto:
                expect = 2 if redirect else 0
                options["veto"] += 1
        else:
            require(prior == proposed == -1, "Unexpected extra check")
        require(act == expect, "Bad redirection")
        protected += int(act == 2)
        samples.append((active,))
        options["shares"] += int(act == 1)
    return samples, dict(
        forks=protected, old_rows=counters, shares=options["shares"], vetoes=options["veto"],
        redirected=options["veto"] if redirect else 0,
    )


def check(root, ungraded=False):
    old, logs = registry(root)
    if not ungraded:
        outcomes = read(root, "fallback-counts.json.gz")
        originals = read(root, "large-counts.json.gz")
        require(len(outcomes) == len(originals) == len(logs), "Missing scores")
    totals = [Counter() for _ in NAMES]
    paths = []
    for h, block in enumerate(logs):
        require(len(block["digest"]) == 64 and len(block["rows"]) == ARMS
                and all(c in "0123456789abcdef" for c in block["digest"]), "Archive shape")
        require([r[:10] for r in block["rows"][0]] == old[h]["rows"][0], "Control mismatch")
        if not ungraded:
            require(len(outcomes[h]) == ARMS, "Missing outcome arm")
            require(outcomes[h][0] == originals[h][0], "Baseline outcome")
        effects = []
        prefixes = {}
        for i, rows in enumerate(block["rows"]):
            info, counts = validate(rows, i)
            totals[i].update(counts)
            marks = None if ungraded else outcomes[h][i]
            if marks is not None:
                start = check_marks(rows, marks, info)
                if not i:
                    first = start
                require(start == first, "Different frozen origins")
                final = gain = loss = swap = 0
            prefix = ()
            for t, r in enumerate(rows):
                trial = r[:1] + r[2:]
                if marks is not None:
                    z = marks["tasks"][t]
                    trial += z[:6]
                    immediate = z[1] if r[1] else z[0]
                    gain += immediate-z[0]
                    loss += immediate-z[6]
                    final += z[6]
                    swap += z[8]
                require(prefixes.setdefault(prefix, trial) == trial, "Different evidence at same state")
                prefix += (r[1],)
            if marks is not None:
                panel = sum(marks["panel"][-1]) - sum(marks["panel"][0])
                totals[i].update(final=final, gain=gain, loss=loss, swap=swap, panel=panel)
                effects.append(final)
        if not ungraded:
            paths.append(effects)
    result = {}
    for name, c in zip(NAMES, totals, strict=True):
        row = {f: c[f] / 296 for f in ("shares", "forks", "redirected", "vetoes")}
        row["old_rows"] = c["old_rows"] / P
        if not ungraded:
            for field in ("final", "swap", "gain", "loss"):
                row[field] = 100 * c[field] / (48 * P)
            row["panel"] = 100 * c["panel"] / (296 * 336)
        result[name] = {k: round(v, 6) for k, v in row.items()}
    if not ungraded:
        orig = read(root, "summary.json")["models"]["large"]["arms"]["original"]
        for col, ref in (("gain", "gain"), ("loss", "loss"), ("swap", "swap"),
                         ("final", "final"), ("panel", "unseen_net"), ("forks", "mean_forks")):
            require(abs(result["sample_keep"][col] - orig[ref]) < 1.1e-6, "Control effect")
    return result, paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=d.OUT)
    p.add_argument("--ungraded", action="store_true")
    args = p.parse_args()
    means, _ = check(args.root, args.ungraded)
    if not args.ungraded:
        require(read(args.root, "fallback.json")["means"] == means, "Bad means")
    print("Verified four matched policies and their common prefixes")
    print(json.dumps(means))


if __name__ == "__main__":
    main()
