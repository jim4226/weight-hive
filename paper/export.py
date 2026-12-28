"""Export per-source effects from raw counts, independently of prospect.analysis."""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from prospect import paired_plan as extra, plan  # noqa: E402


def validate(x, label):
    if not x:
        raise ValueError("Unexpected " + label)


def as_rate(x, n):
    return 100 * x / n


def verify_primary(deltas, published):
    # Keep the numerator an integer until the final division.
    validate(len(deltas) == 55, "source count")
    rng = random.Random(20261228)
    boot = sorted(sum(rng.choices(deltas, k=55)) for _ in range(10_000))
    n = 55 * 16 * 48
    desired = [published["delta"], *published["interval"]]
    for target, b in zip(desired, [sum(deltas), boot[249], boot[9749]], strict=True):
        validate(abs(target - as_rate(b, n)) <= 0.00000051, "paired accuracy or interval")
    validate(sum(d > 0 for d in deltas) == published["better"], "better count")
    validate(sum(d < 0 for d in deltas) == published["worse"], "worse count")
    validate(sum(d == 0 for d in deltas) == published["tied"], "tie count")


def rows(folder, name):
    def load(s):
        return json.loads((folder / f"{name}-{s}.json").read_bytes())

    tasks = json.loads((folder / "tasks.json").read_bytes())["tasks"]
    core, secondary = load("counts"), load("paired-counts")
    accumulator = {k: {} for k in plan.STUDY}
    visit = {k: {} for k in plan.STUDY}

    def add(m, k, tag, x):
        validate(type(x) is int and 0 <= x <= 48, "number correct")
        m[k][tag] = m[k].get(tag, 0) + x

    primary = plan.TRAJECTORIES.index("checked")
    for (_, _, j, panel, stream), a, b in zip(
        plan.runs(), core["runs"], secondary["runs"], strict=True
    ):
        for i, key in enumerate(panel):
            obs = a["panel"][primary]
            validate(
                obs[0][i] == core["controls"]["correct"][j][0][plan.STUDY.index(key)], "start score"
            )
            for s, step in enumerate(plan.CHECKS):
                add(accumulator, key, "checked_" + str(step), obs[s][i])
            for tag, v in zip((*plan.TRAJECTORIES, "bias"), a["panel"], strict=True):
                if tag != "checked":
                    add(accumulator, key, tag + "_44", v[-1][i])
            for tag, v in zip(extra.POLICIES, b["scheduled"], strict=True):
                if tag not in extra.INITIAL:
                    add(accumulator, key, tag + "_44", v[-1][i])
            add(
                accumulator,
                key,
                "two_reads",
                core["controls"]["correct"][j][1][plan.STUDY.index(key)],
            )
        for i, key in enumerate(stream):
            add(visit, key, "checked_before", a["old"][primary][0][i])
            add(visit, key, "checked_after", a["old"][primary][1][i])
            for tag, v in zip(plan.TRAJECTORIES, a["old"], strict=True):
                add(visit, key, tag, v[2][i])
            for tag, v in zip(extra.POLICIES, b["returning"], strict=True):
                if tag not in extra.INITIAL:
                    add(visit, key, tag, v[i])
            for tag, v in zip(plan.STATIC, core["controls"]["correct"][j], strict=True):
                add(visit, key, tag, v[plan.STUDY.index(key)])
    d = [v["checked_44"] - v["checked_0"] for v in accumulator.values()]
    verify_primary(d, load("stats")["contrasts"]["new checked - base"])
    verify_primary(
        [v["distill_44"] - v["checked_0"] for v in accumulator.values()],
        load("paired-stats")["delta"]["distill"],
    )
    for k in plan.STUDY:
        info = tasks[k]
        for tag in ("category", "name"):
            validate(info[tag][:1].isalpha(), "spreadsheet label")
        validate(visit[k]["base"] == 4 * accumulator[k]["checked_0"], "exposure ratio")
        yield dict(
            model=name,
            task=k,
            fold=1 + plan.STUDY.index(k) % 5,
            source=info["name"],
            category=info["category"],
            new_denominator=16 * 48,
            **{"new_" + h: x for h, x in accumulator[k].items()},
            return_denominator=64 * 48,
            **{"return_" + h: x for h, x in visit[k].items()},
        )


def diagnostics(folder, model):
    # Descriptive breakdown added after inspecting practice counts. The same
    # pass definition applies within each row but differs between check types.
    for src, policies in (("probes", plan.TRAJECTORIES), ("paired-counts", extra.OFFERED)):
        runs = json.loads((folder / f"{model}-{src}.json").read_bytes())["runs"]
        for col, tag in enumerate(policies):
            items = [z for v in runs for z in v["decisions"][col]]
            n = len(items)
            validate(n == 3520, "schedule length")
            counts = list(zip(*items, strict=True))
            proposal, action = counts[:2]
            veto_current = sum(
                p != 0 and p != a and y <= x for p, a, x, y in zip(proposal, action, *counts[6:8])
            )
            veto_past = sum(
                p == 1 and a == 0 and y > x and v < u for p, a, _, _, _, _, x, y, u, v in items
            )
            validate(
                veto_current + veto_past == sum(p != a for p, a in zip(proposal, action)),
                "veto reasons",
            )
            check = (
                "agreement"
                if tag in ("agreement", "blind")
                else "teacher"
                if tag in extra.OFFERED
                else "reference"
            )
            data = dict(
                model=model,
                policy=tag,
                check=check,
                offers=n,
                proposed_keep=proposal.count(0),
                proposed_share=proposal.count(1),
                proposed_fork=proposal.count(2),
                deployed_keep=action.count(0),
                deployed_share=action.count(1),
                deployed_fork=action.count(2),
                veto_new=veto_current,
                veto_replay_after_gain=veto_past,
                new_questions=16 * n,
                replay_questions=16 * (n - len(runs)),
            )
            for phase, idx in (("probe", 2), ("audit", 6)):
                x, y, u, v = counts[idx : idx + 4]
                for field, values in (("parent", x), ("edit", y), ("prior", u), ("prior_edit", v)):
                    data[phase + "_" + field] = sum(values)
                data[phase + "_gain"] = sum(r > s for r, s in zip(y, x))
                data[phase + "_loss"] = sum(r < s for r, s in zip(y, x))
            yield data


def csv_data(records):
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return out.getvalue().encode("utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    where = ROOT / plan.PUBLIC / "by-task.csv"
    for fname, collect in (("by-task", rows), ("by-policy", diagnostics)):
        data = csv_data([row for m in extra.MODELS for row in collect(where.parent, m)])
        path = where.parent / (fname + ".csv")
        if args.check:
            validate(path.read_bytes() == data, fname + " export")
        else:
            path.write_bytes(data)
    print("Verified 165 model-task rows, 51 policy summaries and six paired intervals.")


if __name__ == "__main__":
    main()
