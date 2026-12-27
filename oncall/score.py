"""Evaluate a stream without retroactively applying tools created later."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np

from direct.core import DRAWS, N, shuffled_search
from direct.run import write_new
from direct.score import csv_write
from hive.fastweights import Features
from hive.intent_data import digest
from routing.collect import require_frozen, router
from routing.policy import Centered, Support
from .collect import settings
from .policy import allocate, evidence, routes
from .split import verified


def summarize(rows, tools):
    """Use units of 1/100 of a correct answer to retain exact random decisions."""

    def col(key):
        return np.asarray([r[key] for r in rows], dtype=int)

    t = col("target")
    top, second, vote = col("caller"), col("runner"), col("memory")
    eligible = col("slot") >= 0
    allowed = eligible & (second == vote)
    correct = t == top
    lost = ~correct
    repair = t == second
    methods = {}
    totals = {}

    def add(name, counts, calls=0):
        if np.any((counts < 0) | (counts > DRAWS)):
            raise ValueError("Invalid draw counts")

        def tally(c):
            amount = int(c.sum())
            if name.startswith("random"):
                return amount / DRAWS
            if amount % DRAWS:
                raise ValueError("Fractional result for a deterministic policy")
            return amount // DRAWS

        totals[name] = int(counts.sum())
        methods[name] = dict(
            accuracy=totals[name] / (DRAWS * len(t)),
            fixed=tally(counts[lost]),
            broken=tally(DRAWS - counts[correct]),
            calls=int(calls),
        )

    original = DRAWS * correct
    add("caller", original)
    add("memory", DRAWS * (vote == t))
    add("switch", DRAWS * (np.where(allowed, second, top) == t))
    for mode in ("center", "writer", "random"):
        x = col(mode)
        if np.any(x[~eligible] != -1):
            raise ValueError("Tool results before allocation")
        if mode == "random":
            if np.any((x[eligible] < 0) | (x[eligible] > DRAWS)):
                raise ValueError("Invalid number of switches")
            counts = correct * (DRAWS - x) + repair * x
        else:
            if np.any(eligible & (x != top) & (x != second)):
                raise ValueError("Unexpected specialist result")
            counts = DRAWS * (x == t)
        add(mode, np.where(eligible, counts, original), eligible.sum())
        add(mode + "_checked", np.where(allowed, counts, original), allowed.sum())
    result = totals["writer_checked"]
    passed = (result - totals["caller"]) * 100 >= len(t) * DRAWS and result > max(
        totals[p] for p in ("switch", "center_checked", "random_checked")
    )
    return dict(
        cases=len(rows),
        tools=len(tools),
        reused=sum(d["uses"] > 0 for d in tools),
        eligible=int(eligible.sum()),
        allowed=int(allowed.sum()),
        repairable=int((eligible & repair).sum()),
        repairable_allowed=int((allowed & repair).sum()),
        passed=passed,
        methods=methods,
    )


def score_slot(table, t, j, rows, state):
    support = Support.make(state, evidence(table, t.pair, j))
    edit, _ = support.replay(state["steps"])
    if not np.array_equal(edit, state["writer"]):
        raise ValueError("Different accepted edit")
    query = Features(state["query"], state["qres"])
    if len(query.z) != max(1, len(t.uses)):
        raise ValueError("Wrong number of queries")
    calibrated = Centered(support.basis.table(query), support.adjusted.mu)
    writer = calibrated.margin(edit)
    live = float(state["actual"][0]) - calibrated.mu
    error = abs(float(writer[0]) - live)
    if not error < 0.02 or (live > 0) != (writer[0] > 0) or not bool(state["restored"]):
        raise ValueError("Live probe or restoration mismatch")
    center = calibrated.margin(np.zeros(N))
    random = shuffled_search(support.adjusted[N:], support.y[N:], j)
    sampled = calibrated.margin(random) > 0
    for k, i in enumerate(t.uses):
        r = rows[i]
        if r["slot"] != j or i < t.born or sorted([r["caller"], r["runner"]]) != list(t.pair):
            raise ValueError("Attempt to use an unavailable tool")
        r.update(
            writer=t.pair[int(writer[k] > 0)],
            center=t.pair[int(center[k] > 0)],
            random=int((sampled[:, k] == (r["runner"] == t.pair[1])).sum()),
        )
    return dict(
        slot=j,
        first=t.pair[0],
        second=t.pair[1],
        born=t.born,
        uses=len(t.uses),
        checked=1,
        edits=int(np.count_nonzero(edit)),
        max_error=error,
    )


def run(root, direct, routing, cache, out):
    require_frozen(routing, direct)
    env = json.loads((cache / "environment.json").read_bytes())
    if env != settings(routing, env["device"]):
        raise ValueError("Recording setup changed")
    lock = json.loads((cache / "route-lock.json").read_bytes())
    if digest(cache / "first.npz") != lock["first"]:
        raise ValueError("First-pass responses changed")
    names, table, requests = verified(root)
    with np.load(cache / "first.npz", allow_pickle=False) as f:
        decisions = routes(router(routing), f["vectors"])
        if not np.array_equal(decisions, f["decisions"]):
            raise ValueError("Caller disagreeing")
    tools, slots = allocate(decisions)
    rows = [
        dict(
            row=i,
            target=y,
            caller=int(a),
            runner=int(b),
            memory=int(m),
            slot=int(j),
            center=-1,
            writer=-1,
            random=-1,
        )
        for (i, _, y), (a, b, m), j in zip(requests, decisions, slots, strict=True)
    ]
    checks = json.loads((cache / "checked.json").read_bytes())
    ledgers = []
    for j, (t, h) in enumerate(zip(tools, checks, strict=True)):
        path = cache / f"{j:02}.npz"
        if digest(path) != h:
            raise ValueError("Tool archive changed")
        with np.load(path, allow_pickle=False) as f:
            ledgers.append(score_slot(table, t, j, rows, f))
    summary = summarize(rows, ledgers)
    out.mkdir(exist_ok=False, parents=True)
    csv_write(out / "predictions.csv", rows)
    csv_write(out / "tools.csv", ledgers)
    write_new(out / "summary.json", dict(summary, environment=env, labels=names))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--direct", type=Path, default=Path("cache/direct"))
    cli.add_argument("--routing", type=Path, default=Path("cache/routing"))
    cli.add_argument("--cache", type=Path, default=Path("cache/oncall"))
    cli.add_argument("--out", type=Path, required=True)
    a = cli.parse_args()
    run(a.assets, a.direct, a.routing, a.cache, a.out)
