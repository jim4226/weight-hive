"""Compare a wider specialist bank with a backup under hypothetical slot failures.

Post hoc replay on the released counts. Keys remain known, a failed slot is
detectable, and an unavailable specialist falls back to the frozen parent.
"""

import argparse
from collections import Counter, defaultdict
import json
from math import comb

from . import design as d, inclusion, lock, reference_audit as ra
from .verify import require

MODELS = {"large": "Qwen2.5 1.5B", "qwen": "Qwen2.5 0.5B", "smol": "SmolLM2 360M"}


def allocate(practice, slots, *, backup=False):
    """Return task indices per storage slot. Only practice scores enter this step."""
    require(type(slots) is int and 2 <= slots <= len(practice),
            "Need at least two slots and no more slots than tasks")
    order = ra.ranked(practice)[:slots]
    if backup:
        order[-1] = order[0]
    return tuple(order)


def distribution(bank, missing):
    """Exact counts of paired gains over equally likely sets of failed slots.

    There is one (fitted gain, reversed gain, copies) row per *task*. Multiple
    surviving copies give its gain only once. Both scores use the same failures.
    """
    slots = sum(copies for _, _, copies in bank)
    require(type(missing) is int and 0 <= missing <= slots, "Invalid number of failed slots")
    require(all(type(n) is int and n > 0 for _, _, n in bank), "Invalid copy count")
    live = slots - missing
    # states[r][(x,y)] counts ways to have r working slots worth x,y answers.
    states = [defaultdict(int) for _ in range(live + 1)]
    states[0][0, 0] = 1
    seen = 0
    for x, y, copies in bank:
        seen += copies
        # Descend so this task cannot contribute twice. Ignore partial states
        # with too few working slots to reach the target using the rest.
        first = max(1, live - (slots - seen))
        for r in range(min(live, seen), first - 1, -1):
            for kept in range(1, min(copies, r) + 1):
                ways = comb(copies, kept)
                for (a, b), count in states[r-kept].items():
                    states[r][a+x, b+y] += count * ways
    result = states[live]
    require(sum(result.values()) == comb(slots, missing), "Missing failure patterns")
    return result


def summarize(banks, missing, questions):
    """Equal weight per history, then per failure pattern. Ties never count as wins."""
    require(bool(banks) and questions > 0, "No histories or questions")
    totals = Counter()
    robust = histories = 0
    slots = sum(n for _, _, n in next(iter(banks)))
    for bank, copies in banks.items():
        require(sum(n for _, _, n in bank) == slots, "Banks have different capacities")
        outcomes = distribution(bank, missing)
        histories += copies
        if all(x > 0 and y > 0 for x, y in outcomes):
            robust += copies
        for pair, ways in outcomes.items():
            totals[pair] += copies * ways
    cases = sum(totals.values())
    answer_gain = {name: sum(v[i]*ways for v, ways in totals.items())
                   for i, name in enumerate(ra.FIELD)}
    return dict(
        cases=cases,
        answer_gain=answer_gain,
        gain_pp={key: round(100*value/(cases*questions), 6) for key, value in answer_gain.items()},
        wins={name: sum(ways for v, ways in totals.items() if v[i] > 0)
              for i, name in enumerate(ra.FIELD)},
        wins_both=sum(ways for (x, y), ways in totals.items() if x > 0 and y > 0),
        histories=histories,
        histories_winning_every_pattern=robust,
    )


def replay(ledger, slots, missing):
    """Reduce independent frozen-parent fits to banks of task-level score pairs."""
    groups = {"distinct": Counter(), "backup": Counter()}
    for _, _, j, _, order in d.runs():
        rows = [ledger[j, key] for key in order]
        practice = [r[0] for r in rows]
        for name in groups:
            assignments = Counter(allocate(practice, slots, backup=name == "backup"))
            # Collapse equivalent histories only AFTER the practice ranking and
            # tie-break. Distinct tasks with identical gains stay separate rows.
            bank = tuple(sorted((rows[i][1], rows[i][2], n) for i, n in assignments.items()))
            groups[name][bank] += 1
    return {name: [dict(missing=r, **summarize(banks, r, d.N*d.TEST))
                   for r in sorted({0, missing})]
            for name, banks in groups.items()}


def analysis(root, slots, missing):
    lock.verify()
    refs = json.loads((root / "references.json").read_bytes())["models"]
    report = {}
    for model in d.MODELS:
        result = replay(inclusion.records(root, model), slots, missing)
        # Both intact banks have published scores. The backup occupies one
        # slot, so it covers exactly the first slots-1 distinct tasks.
        for name, count in (("distinct", slots), ("backup", slots-1)):
            for field in ra.FIELD:
                curve = refs[model]["curve_" + field]
                delta = curve[count]["ranked"] - curve[0]["ranked"]
                # The two inputs and this report each round to six decimals.
                require(abs(delta - result[name][0]["gain_pp"][field]) <= 0.00000151,
                        "An intact bank disagrees with the released reference curve")
        report[model] = result
    return dict(slots=slots, questions_per_history=d.N*d.TEST, models=report)


def display(report):
    print("Post hoc replay with unavailable slots, known task keys and a frozen fallback.")
    print(f"{report['slots']} slots. Gains in percentage points against the frozen parent.")
    print("Both = strict wins on both mappings. Robust = wins for every failure pattern.")
    print(f"{'Model':13} {'Layout':8} {'Lost':5} {'Fitted':>8} {'Reversed':>9} "
          f"{'Both / cases':>24} {'Robust / histories':>20}")
    for model, result in report["models"].items():
        for name, rows in result.items():
            for row in rows:
                gain = row["gain_pp"]
                both = f"{row['wins_both']}/{row['cases']}"
                robust = f"{row['histories_winning_every_pattern']}/{row['histories']}"
                print(f"{MODELS[model]:13} {name:8} {row['missing']:<5} {gain['fitted']:+8.3f} "
                      f"{gain['reversed']:+9.3f} {both:>24} {robust:>20}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, default=ra.BUDGET, help="Storage slots, 2 through 30")
    p.add_argument("--missing", type=int, default=1, help="Exactly this many slots become unavailable")
    p.add_argument("--json", action="store_true", help="Include exact answer counts and both win counts")
    args = p.parse_args()
    if not 2 <= args.slots <= d.N or not 0 <= args.missing <= args.slots:
        p.error(f"require 2 <= slots <= {d.N} and 0 <= missing <= slots")
    report = analysis(d.OUT, args.slots, args.missing)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        display(report)


if __name__ == "__main__":
    main()
