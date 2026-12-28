"""Recompute the paper tables using task counts alone. Standard library only."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import fmean

from . import plan


N, T = plan.N, len(plan.STUDY)
PANEL = plan.TRAJECTORIES + ("bias",)
CONDS = ("keep", "share", "fork")
ORDERED = tuple(plan.runs())


def demand(test, message):
    if not test:
        raise ValueError(message)


def integers(x, shape, cap):
    if shape:
        demand(type(x) is list and len(x) == shape[0], "Incorrect dimensions")
        for v in x:
            integers(v, shape[1:], cap)
    else:
        demand(type(x) is int and 0 <= x <= cap, "Invalid count")


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [rounded(v) for v in x]
    return round(x, 6) if isinstance(x, float) else x


def interval(vector):
    """Paired task bootstrap, conditional on the realized set of trajectories."""
    demand(len(vector) == T, "Missing task")
    rng = random.Random(20261228)
    draws = []
    for _ in range(10000):
        draws.append(fmean(rng.choices(vector, k=T)))
    draws.sort()
    return [draws[249], draws[9749]]


def contrast(a, b):
    delta = [x - y for x, y in zip(a, b, strict=True)]
    return dict(
        delta=fmean(delta),
        interval=interval(delta),
        better=sum(x > 0 for x in delta),
        tied=delta.count(0),
        worse=sum(x < 0 for x in delta),
    )


def vector():
    return [0] * T


def rate(n, den):
    return 100 * n / den if den else None


def scaled(v, den):
    return [rate(x, den) for x in v]


def align(first, second, both, total):
    """Counts for matched pairs under the same weights with opposite mappings."""
    wrong = total - first - second + both
    split = total - both - wrong
    demand(min(wrong, both, split) >= 0 and both <= min(first, second), "Impossible reversal table")
    return dict(
        both_right=rate(both, total),
        both_wrong=rate(wrong, total),
        split=rate(split, total),
        average=rate(first + second, 2 * total),
        accuracy=rate(first, total),
        reverse=rate(second, total),
    )


def rule(scores):
    return scores.index(max(scores))


def utility(row):
    b, c, p, q = row
    return b + p, c + q, c + p


def collect_scores(counts):
    """Recover paired task-level outcomes before summarizing across tasks."""
    fixed = counts["controls"]
    integers(fixed["correct"], (2, len(plan.STATIC), T), N)
    integers(fixed["both"], (len(plan.STATIC), T), N)
    integers(fixed["letter_b"], (2, T), N)
    fixed_pairs = {}
    values = {}
    for k, tag in enumerate(plan.STATIC):
        x, y = [r[k] for r in fixed["correct"]]
        values[tag] = scaled([a + b for a, b in zip(x, y)], 2 * N)
        fixed_pairs[tag] = align(sum(x), sum(y), sum(fixed["both"][k]), T * N)
        for a, b, c in zip(x, y, fixed["both"][k]):
            align(a, b, c, N)
    demand(fixed["correct"][0][1] == fixed["correct"][1][1], "Paired baseline changed")

    cv = {tag: [vector() for _ in plan.CHECKS] for tag in PANEL}
    old = {tag: [vector() for _ in range(5)] for tag in plan.TRAJECTORIES}
    by_flip = {tag: [[0] * 5 for _ in (0, 1)] for tag in PANEL}
    run_gains = defaultdict(list)
    for result, (f, s, j, panel, order) in zip(counts["runs"], ORDERED, strict=True):
        integers(result["panel"], (len(PANEL), 5, 11), N)
        integers(result["old"], (len(old), 5, 44), N)
        for tag, rows in zip(PANEL, result["panel"]):
            demand(rows[0] == [fixed["correct"][j][0][k - 5] for k in panel], "Bad zero shot")
            for b, by_key in enumerate(rows):
                by_flip[tag][j][b] += sum(by_key)
                for k, n in zip(panel, by_key):
                    cv[tag][b][k - 5] += n
            run_gains[tag].append(rate(sum(rows[-1]) - sum(rows[0]), 11 * N))
        for tag, rows in zip(old, result["old"]):
            for r, by_key in enumerate(rows):
                for k, n in zip(order, by_key):
                    old[tag][r][k - 5] += n
            for a, b, c in zip(*rows[2:]):
                align(a, b, c, N)
    panel_trials = 2 * plan.ORDERS
    repeats = (plan.FOLDS - 1) * panel_trials
    pairs = {
        name: align(*[sum(r) for r in rows[2:]], repeats * T * N) for name, rows in old.items()
    }
    returned = {name: [scaled(row, repeats * N) for row in rows[:4]] for name, rows in old.items()}
    fresh = {name: [scaled(row, panel_trials * N) for row in rows] for name, rows in cv.items()}
    end = {name: v[2] for name, v in returned.items()} | values
    return (
        fresh,
        returned,
        end,
        dict(
            new={tag: list(map(fmean, rows)) for tag, rows in fresh.items()},
            final={tag: fmean(row) for tag, row in end.items()},
            return_stages={tag: list(map(fmean, rows)) for tag, rows in returned.items()},
            order_pairs=pairs | fixed_pairs,
            base_b_pct=[rate(sum(v), T * N) for v in fixed["letter_b"]],
            flips={
                name: [scaled(v, T * N * plan.ORDERS) for v in rows]
                for name, rows in by_flip.items()
            },
            seed_deltas={
                name: [
                    fmean(delta for delta, meta in zip(vals, ORDERED) if meta[1] == s)
                    for s in range(plan.ORDERS)
                ]
                for name, vals in run_gains.items()
            },
        ),
    )


def test_moves(tag, row, fold, seed, t):
    s, a, b, c, p, q, r, w, m, n = row
    demand(max(s, a) <= 2 and (t > 0 or p == q == m == n == 0), "Unavailable action or replay")
    prop = utility(row[2:6])
    audit = utility(row[6:])
    if tag.startswith("share"):
        demand(s == 1, "Missing share")
    if tag.startswith("fork"):
        demand(s == 2, "Missing fork")
    if tag.startswith("rule"):
        demand(s == rule(prop), "Rule disagreement")
    if tag == "random_checked":
        demand(s == plan.random_action(fold, seed, t), "Changed random proposal")
    veto = w <= r or (s == 1 and n < m)
    require = s if tag in ("rule", "model", "share", "fork") or not veto else 0
    demand(a == require, "Veto disagreement")
    return prop, audit


def effect_row(rows):
    """Each previously exposed task counts once per opportunity. No trajectory claims."""
    if not rows:
        return {"offers": 0}
    n = len(rows)
    key, old, nold, held = map(list, zip(*rows))
    return dict(
        offers=n,
        better=sum(k > 0 for k in key),
        worse=sum(k < 0 for k in key),
        same=key.count(0),
        local=rate(sum(key), n * N),
        prior=rate(sum(old), sum(nold) * N),
        exposed=sum(nold),
        unseen=rate(sum(held), 11 * n * N),
    )


def inspect_details(counts, probes):
    by_tag = {k: Counter() for k in plan.TRAJECTORIES}
    steps = defaultdict(list)
    vote = [Counter() for _ in range(4)]
    by_gap = defaultdict(list)
    for result, log, (f, s, j, panel, order) in zip(
        counts["runs"], probes["runs"], ORDERED, strict=True
    ):
        integers(log["decisions"], (len(by_tag), 44, 10), 16)
        integers(log["limits"], (len(by_tag), 44), 1)
        integers(log["shadow"], (44,), 2)
        effects = result["effects"]
        demand(len(effects) == 44, "Missing counterfactual")
        for k, tag in enumerate(by_tag):
            cnt = by_tag[tag]
            track = result["old"][k]
            before, post, last = track[:3]
            clones = 0
            if tag == "checked":
                # Only shared writes change other keys. Their measured effects
                # telescope exactly, both on old keys and on the fixed panel.
                traces = log["decisions"][k]
                checkpoints = result["panel"][k]

                def shared(start, stop, field):
                    return sum(effects[t][field] for t in range(start, stop) if traces[t][1] == 1)

                for b in range(4):
                    diff = sum(checkpoints[b + 1]) - sum(checkpoints[b])
                    demand(
                        diff == shared(11 * b, 11 * (b + 1), 3), "Panel drift disagrees with writes"
                    )
                demand(
                    sum(last) - sum(post) == shared(0, 44, 1),
                    "Retention drift disagrees with writes",
                )
            cnt["clipped"] += sum(log["limits"][k])
            for t, row in enumerate(log["decisions"][k]):
                offered, chosen = row[:2]
                prop, audit = test_moves(tag, row, f, s, t)
                cnt[f"proposed_{CONDS[offered]}"] += 1
                cnt[CONDS[chosen]] += 1
                cnt["max_probe"] += int(prop[offered] == max(prop))
                cnt["max_audit"] += int(audit[offered] == max(audit))
                cnt["vetoed"] += int(offered != chosen)
                cnt["opportunities"] += 1
                cnt["probe_regret"] += max(prop) - prop[offered]
                cnt["audit_regret"] += max(audit) - audit[offered]
                if chosen == 0:
                    demand(before[t] == post[t], "Reject changed immediate answers")
                if chosen == 2:
                    demand(post[t] == last[t], "Clone overwritten")
                if tag == "student":
                    shadow = log["shadow"][t]
                    c = vote[t // 11]
                    c["offers"] += 1
                    c["wins"] += int(audit[offered] > audit[shadow])
                    c["losses"] += int(audit[offered] < audit[shadow])
                    c["changed"] += int(offered != shadow)
                    c["extra_passes"] += audit[offered] - audit[shadow]
                    c["audit_hits"] += int(audit[offered] == max(audit))
                    c["shadow_hits"] += int(audit[shadow] == max(audit))
                    c["questions"] += 16 if t == 0 else 32
                if tag == "checked":
                    e = effects[t]
                    local, prior, exposed, unseen = e
                    demand(
                        all(type(x) is int for x in e)
                        and exposed == t - clones
                        and abs(prior) <= N * exposed
                        and abs(unseen) <= 11 * N
                        and 0 <= before[t] + local <= N,
                        "Counterfactual out of range",
                    )
                    demand(chosen == 0 or local == post[t] - before[t], "Counterfactual disagrees")
                    steps[CONDS[chosen]].append(e)
                    if offered != chosen:
                        steps["vetoed"].append(e)
                    # Stratify all proposals by the signed change on the replay audit.
                    label = (
                        "no_current_gain"
                        if row[7] <= row[6]
                        else (
                            "past_gain"
                            if row[9] > row[8]
                            else "past_tie"
                            if row[9] == row[8]
                            else "past_loss"
                        )
                    )
                    by_gap["no_replay" if t == 0 else label].append(e)
                clones += int(chosen == 2)
    decisions = {}
    for tag, c in by_tag.items():
        n = c["opportunities"]
        decisions[tag] = dict(
            offered=[c["proposed_" + k] for k in CONDS],
            kept=[c[k] for k in CONDS],
            vetoed=c["vetoed"],
            at_cap=c["clipped"],
            best_on_probe=rate(c["max_probe"], n),
            best_on_audit=rate(c["max_audit"], n),
            lost_on_probe=c["probe_regret"] / n,
            lost_on_audit=c["audit_regret"] / n,
        )
    return dict(
        decisions=decisions,
        effects={k: effect_row(steps[k]) for k in (*CONDS, "vetoed")},
        audit_groups={k: effect_row(rows) for k, rows in by_gap.items()},
        learning=[
            {
                k: c[k]
                for k in (
                    "offers",
                    "wins",
                    "losses",
                    "changed",
                    "extra_passes",
                    "audit_hits",
                    "shadow_hits",
                    "questions",
                )
            }
            for c in vote
        ],
    )


def aggregate(counts, probes):
    for field in ("commitment", "model", "protocol"):
        demand(probes[field] == counts[field], "Unmatched scores")
    fresh, returned, end, tables = collect_scores(counts)
    details = inspect_details(counts, probes)
    zero = fresh["checked"][0]
    demand(all(rows[0] == zero for rows in fresh.values()), "Unmatched start")
    demand(
        zero == end["base"] == fresh["fork"][-1] == fresh["fork_checked"][-1], "Frozen model moved"
    )
    d = [x - y for x, y in zip(fresh["checked"][-1], zero)]
    tables["fold_deltas"] = [fmean(d[i :: plan.FOLDS]) for i in range(plan.FOLDS)]
    totals = [
        sum(sum(row["panel"][plan.TRAJECTORIES.index("checked")][i]) for row in counts["runs"])
        for i in range(5)
    ]
    tables["monotone"] = all(a < b for a, b in zip(totals, totals[1:]))
    tables["correct_by_checkpoint"] = totals
    tables["decomposition"] = {
        name: dict(
            inherited=fmean(pre) - fmean(zero),
            local=fmean(post) - fmean(pre),
            later=fmean(last) - fmean(post),
            total=fmean(last) - fmean(zero),
        )
        for name, (pre, post, last, cross) in returned.items()
    }
    contrasts = {}
    for tag in (
        "checked",
        "student",
        "agreement",
        "blind",
        "model",
        "rule_checked",
        "share",
        "bias",
    ):
        contrasts["new " + tag + " - base"] = contrast(fresh[tag][-1], zero)
    for tag in ("share", "model", "student", "rule_checked", "bias"):
        contrasts["new checked - " + tag] = contrast(fresh["checked"][-1], fresh[tag][-1])
    for tag in (
        "checked",
        "student",
        "agreement",
        "blind",
        "fork",
        "local48",
        "two_shot",
        "offset",
        "share",
        "rule_checked",
    ):
        contrasts["old " + tag + " - base"] = contrast(end[tag], zero)
    for tag in ("fork", "share", "model", "student", "rule_checked", "local48", "offset"):
        contrasts["old checked - " + tag] = contrast(end["checked"], end[tag])
    contrasts["old checked - immediate"] = contrast(end["checked"], returned["checked"][1])
    return rounded(
        dict(
            model=counts["model"],
            commitment=counts["commitment"],
            protocol=counts["protocol"],
            **tables,
            **details,
            contrasts=contrasts,
        )
    )


def read(folder, model):
    return tuple(
        json.loads((folder / f"{model}-{tag}.json").read_bytes()) for tag in ("counts", "probes")
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=(*plan.MODELS, "large"))
    p.add_argument("--folder", type=Path, default=plan.OUTPUT)
    a = p.parse_args()
    summary = aggregate(*read(a.folder, a.model))
    out = a.folder / (a.model + "-stats.json")
    raw = (
        json.dumps(summary, sort_keys=True, ensure_ascii=True, allow_nan=False, indent=2) + "\n"
    ).encode("ascii")
    if not out.exists():
        with out.open("xb") as f:
            f.write(raw)
    demand(raw == out.read_bytes(), "Stale summary")
    print(a.model, "new task trajectory", summary["new"]["checked"])
    for k in ("new checked - base", "old checked - base", "old checked - fork"):
        print(k, summary["contrasts"][k])


if __name__ == "__main__":
    main()
