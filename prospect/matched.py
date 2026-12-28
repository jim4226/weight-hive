"""One-step alternatives on the checked histories, computed with integer counts."""

from collections import Counter
from fractions import Fraction as F
from pathlib import Path
import argparse
import json

from . import plan

KEEP, SHARE, FORK = range(3)
OPTIONS = ("observed", "no_veto", "rule", "local")


def actions(row):
    if len(row) != 10:
        raise ValueError("Expected two three-way choices plus two probes")
    ask, move, p0, p1, o0, o1, c0, c1, r0, r1 = row
    if any(a not in (0, 1, 2) for a in (ask, move)):
        raise ValueError("Unexpected choice")
    if any(type(n) is not int or not 0 <= n <= 16 for n in row[2:]):
        raise ValueError("Invalid practice count")
    menu = (p0 + o0, p1 + o1, p1 + o0)
    best = menu.index(max(menu))

    def screen(a):
        return KEEP if c1 <= c0 or (a == SHARE and r1 < r0) else a

    if screen(ask) != move:
        raise ValueError("Cannot recover action")
    return best, dict(observed=move, no_veto=ask, rule=screen(best), local=screen(FORK))


def impact(action, effects, t):
    own, old, exposed, new = effects
    if (
        action not in (0, 1, 2)
        or not 0 <= exposed <= t
        or abs(old) > 48 * exposed
        or abs(own) > 48
        or abs(new) > 528
    ):
        raise ValueError("Incoherent effect")
    return (
        F((action != KEEP) * own, 48),
        F((action == SHARE) * old, 48 * t) if t else None,
        F((action == SHARE) * new, 528),
    )


def signs(x):
    return "gain" if x > 0 else ("loss" if x < 0 else "tie")


def summarize(scores, probes):
    table = {k: Counter() for k in OPTIONS}
    pairs = Counter()
    events = {
        k: Counter(dict(gain=0, tie=0, loss=0))
        for k in ("veto_local", "fork_on_new", "share_on_new")
    }
    ix = plan.TRAJECTORIES.index("checked")
    if any(scores[k] != probes[k] for k in ("model", "commitment", "protocol")):
        raise ValueError("Mismatched runs")
    for result, track in zip(scores["runs"], probes["runs"], strict=True):
        count = 0
        rows = track["decisions"][ix]
        if len(rows) != 44:
            raise ValueError("Expected 44 offers")
        for t, (row, effects) in enumerate(zip(rows, result["effects"], strict=True)):
            best, applied = actions(row)
            proposed, observed = row[:2]
            pairs["offers"] += 1
            pairs["pre"] += int(proposed == best)
            pairs["post"] += int(observed == applied["rule"])
            pairs["prior_den"] += int(t > 0)
            if effects[2] != count:
                raise ValueError("Prior fork count changed")
            count += int(observed != FORK)
            if proposed != observed:
                events["veto_local"][signs(effects[0])] += 1
            if observed:
                name = "share_on_new" if observed == SHARE else "fork_on_new"
                events[name][signs(effects[3])] += 1
            for key, action in applied.items():
                now, previous, unseen = impact(action, effects, t)
                table[key]["local"] += now
                table[key]["panel"] += unseen
                if previous is not None:
                    table[key]["prior"] += previous
                table[key][plan.ACTIONS[action]] += 1
    if (pairs["offers"], pairs["prior_den"]) != (3520, 3440):
        raise ValueError("Incomplete histories")
    endpoints = sum(
        sum(run["panel"][ix][-1]) - sum(run["panel"][ix][0]) for run in scores["runs"]
    )
    if table["observed"]["panel"] != F(endpoints, 528):
        raise ValueError("Panel differences did not telescope")
    data = {}
    for key, row in table.items():
        data[key] = {k: row[k] for k in plan.ACTIONS}
        for k in ("local", "prior", "panel"):
            denom = pairs["prior_den"] if k == "prior" else pairs["offers"]
            data[key][k] = round(float(100 * row[k] / denom), 8)
    return dict(
        effects=data, counts=dict(pairs), signs={k: dict(v) for k, v in events.items()}
    )


def study(src):
    def load(model, name):
        return json.loads((src / (model + "-" + name + ".json")).read_bytes())

    return {
        m: summarize(load(m, "counts"), load(m, "probes"))
        for m in (*plan.MODELS, "large")
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=plan.OUTPUT)
    args = p.parse_args()
    raw = (
        json.dumps(study(args.source), allow_nan=False, sort_keys=True, indent=2) + "\n"
    ).encode()
    output = args.source / "matched.json"
    if not output.exists():
        with output.open("xb") as handle:
            handle.write(raw)
    if output.read_bytes() != raw:
        raise ValueError("Changed existing results")
    print("Checked one-step alternatives on all three models")


if __name__ == "__main__":
    main()
