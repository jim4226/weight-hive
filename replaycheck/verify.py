"""Pure Python audit of released counts and decisions. No source examples required."""

from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from . import design as d, lock


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(name):
    return json.loads(gzip.decompress((d.OUT / (name + ".json.gz")).read_bytes()))


@lru_cache(maxsize=1)
def priority(fold, seed):
    order = d.schedule(fold, seed)[1]
    return [d.priority(fold, seed, order[:t]) for t in range(len(order))]


def inspect(row, extra, ranks, protected, t, toss):
    """Recreate all gates without observing any evaluation outcomes."""
    require(len(row) == 10 and all(type(i) is int for i in row), "Invalid trace")
    vote, take, c, v, p, q, ca, va, pa, qa = row
    require(0 <= vote <= 2 and 0 <= take <= 2, "Invalid action")
    require(all(0 <= n <= d.SIZE for n in row[2:]), "Invalid probe count")
    policies = d.samples(ranks, protected)
    original, exposed, _, _ = policies
    free = t - len(protected)
    if t == 0:
        require((p, q, pa, qa) == (0, 0, 0, 0), "Nonempty first replay")
    require(abs(p - q) <= sum(k not in protected for k, _ in original), "Impossible probe")
    if not free:
        require(pa == qa, "Changed protected answer")
    alt = [qa - pa] * 4
    if extra is not None:
        require(
            len(extra) == 6 and all(type(i) is int and 0 <= i <= d.SIZE for i in extra),
            "Invalid counterfactuals",
        )
        pairs = [(pa, qa)] + list(zip(extra[::2], extra[1::2]))
        alt = [b - a for a, b in pairs]
        known = {}
        for sample, scores in zip(policies, pairs):
            s = frozenset(sample)
            require(s not in known or scores == known[s], "Inconsistent diagnostic")
            known[s] = scores
            require(
                abs(scores[0] - scores[1]) <= sum(k not in protected for k, _ in sample),
                "Impossible diagnostic delta",
            )
    decisions = d.actions(vote, va - ca, alt, free, toss)
    return decisions, original, exposed


def trace(spec, log, rate, counts=None):
    fold, seed, j, panel, order = spec
    require(len(log["sha256"]) == 64 and len(log["rows"]) == 3, "Unexpected history")
    require(len(log["shadows"]) == d.N, "Missing diagnostic")
    audit = []
    previous = []
    for arm, chain in enumerate(log["rows"]):
        require(len(chain) == d.N, "Incomplete trajectory")
        protected = set()
        same = True
        info = []
        for t, (i, row, ranks) in enumerate(zip(order, chain, priority(fold, seed))):
            extra = log["shadows"][t] if arm == 0 else None
            toss = d.coin(fold, seed, t, rate)
            votes, orig, exp = inspect(row, extra, ranks, protected, t, toss)
            require(row[1] == votes[arm], "Veto differs")
            actual = exp if arm == 1 else orig
            immune = sum(key in protected for key, _ in actual)
            require(abs(row[8] - row[9]) <= len(actual) - immune, "Impossible live audit")
            if arm and same:
                ref = log["rows"][0][t]
                expected = log["shadows"][t][:2] if arm == 1 else ref[8:]
                require(
                    row[0] == ref[0] and row[2:8] == ref[2:8] and row[8:] == expected,
                    "Different votes from the same state",
                )
                if counts is not None:
                    require(
                        counts[0]["tasks"][t][:6] == counts[arm]["tasks"][t][:6],
                        "Different consequences from the same state",
                    )
                same = row[1] == ref[1]
            info.append(
                (
                    t - len(protected),
                    votes,
                    immune,
                    len({key for key, _ in actual if key not in protected}),
                )
            )
            if row[1] == d.FORK:
                protected.add(i)
        audit.append(info)
        if counts is not None:
            previous.append(check_marks(chain, counts[arm], info))
    if counts is not None:
        require(len(counts) == 3 and previous[0] == previous[1] == previous[2], "Unequal baseline")
    return audit


def check_marks(chain, series, info):
    """Two independent conservation checks for repeated parent changes."""
    tasks = series["tasks"]
    panel = series["panel"]
    require(len(tasks) == d.N and len(panel) == 4, "Incomplete outcome bank")
    require(
        all(len(p) == d.PANEL and all(0 <= x <= d.TEST for x in p) for p in panel),
        "Invalid panel counts",
    )
    starting = [panel[0]]
    gain = unseen = retention = 0
    for t, (row, score) in enumerate(zip(chain, tasks)):
        require(len(score) == 10 and all(type(i) is int for i in score), "Invalid effects")
        old, new, prior, held, hurt, helped, end, cold, swap, swapcold = score
        require(all(0 <= x <= d.TEST for x in (old, new, end, cold, swap, swapcold)), "Counts")
        require(min(hurt, helped) >= 0 and hurt + helped <= info[t][0], "Wrong exposure")
        require(helped - d.TEST * hurt <= prior <= d.TEST * helped - hurt, "Excess prior delta")
        require(abs(held) <= d.PANEL * d.TEST, "Excess transfer delta")
        if not t:
            require(old == cold, "Incorrect initial response")
        starting.append((cold, swapcold))
        if row[1] == d.SHARE:
            gain += prior
            unseen += held
        elif row[1] == d.FORK:
            require(new == end, "Stored specialist changed its score")
        retention += end - (new if row[1] else old)
        if (t + 1) % 10 == 0:
            require(
                sum(panel[0]) + unseen == sum(panel[(t + 1) // 10]), "Transfer does not telescope"
            )
    require(gain == retention, "Forgetting does not telescope")
    return starting


def releases(scored=True):
    proof = json.loads((d.OUT / "commitment.json").read_bytes())
    require(proof["protocol"] == lock.verify(), "Unrecognized protocol")
    rates = json.loads(d.CAL.read_bytes())
    res = {}
    for m in d.MODELS:
        frozen = proof["models"][m]
        logs = read(m + "-decisions")
        expected = d.hashcode(
            proof["protocol"],
            m,
            [d.digest(p) for p in ("replaycheck/play.py", "replaycheck/predict.py")],
        )
        require(expected == frozen["stamp"], "Modified decision code")
        require(sha256(d.data(logs)).hexdigest() == frozen["digest"], "Log mismatch")
        marks = read(m + "-counts") if scored else [None] * len(logs)
        require(
            len(logs) == len(marks) == frozen["histories"] == len(list(d.runs())),
            "Missing archives",
        )
        res[m] = (logs, marks, rates[m]["coin"])
    return res


def audited(scored=True):
    res = releases(scored)
    prior = {}
    for k, spec in enumerate(d.runs()):
        for m, (logs, marks, rate) in res.items():
            actual = marks[k]
            audit = trace(spec, logs[k], rate, actual)
            if actual is not None:
                j, pane, order = spec[2:]

                # Base outputs cannot depend on which arm or panel was assigned.
                def record(i, flip, correct):
                    key = (m, i, flip)
                    require(prior.setdefault(key, correct) == correct, "Changed base model")

                for key, x in zip(pane, actual[0]["panel"][0]):
                    record(key, j, x)
                for i, a in zip(order, actual[0]["tasks"]):
                    record(i, j, a[7])
                    record(i, 1 - j, a[9])
            yield k, spec, m, logs[k], actual, audit


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decisions-only", action="store_true")
    a = p.parse_args()
    counts = Counter()
    for _, _, m, log, actual, _ in audited(not a.decisions_only):
        for name, chain in zip(d.ARMS, log["rows"]):
            counts[m, name] += len(chain)
    print("Verified", sum(counts.values()), "actions.", dict(counts))


if __name__ == "__main__":
    main()
