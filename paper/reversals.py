"""An exploratory policy-by-answer-order comparison from the public counts."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from prospect import analysis, plan  # noqa: E402

TARGET = ROOT / "paper/reversals.json"


def analysis_for(m):
    counts = json.loads((ROOT / f"results/prospect/{m}-counts.json").read_bytes())
    if counts["model"] != m:
        raise ValueError("Wrong experiment")
    totals = {k: [0, 0, 0] for k in plan.STUDY}
    # Pair within each history, using the same fitted endpoint for both displays.
    for row, (_, _, _, _, order) in zip(counts["runs"], plan.runs(), strict=True):
        p, c = (row["old"][plan.TRAJECTORIES.index(tag)] for tag in ("fork", "checked"))
        for t, i in enumerate(order):
            totals[i][0] += p[2][t] - c[2][t]
            totals[i][1] += p[3][t] - c[3][t]
            totals[i][2] += 1
    if any(n != 64 for _, _, n in totals.values()):
        raise ValueError("Different number of histories")
    fitted, swapped = [
        [row[column] * 100 / (64 * plan.N) for row in totals.values()]
        for column in (0, 1)
    ]
    zero = [0.0] * len(totals)
    avg = [(a + b) / 2 for a, b in zip(fitted, swapped, strict=True)]
    return analysis.rounded(
        {
            "fitted": analysis.contrast(fitted, zero),
            "swapped": analysis.contrast(swapped, zero),
            "gap_change": analysis.contrast(fitted, swapped),
            "equal_mix": analysis.contrast(avg, zero),
            "won_then_lost": sum(a > 0 and b < 0 for a, b, _ in totals.values()),
        }
    )


def render():
    table = {key: analysis_for(key) for key in ("qwen", "smol", "large")}
    return (
        json.dumps(table, indent=2, allow_nan=False, sort_keys=True) + "\n"
    ).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    computed = render()
    if args.check:
        if computed != TARGET.read_bytes():
            raise ValueError("Different reversal effects")
        print(
            "Verified paired changes in the private versus checked policy comparison."
        )
    else:
        TARGET.write_bytes(computed)
        print("Recomputed", TARGET.name)


if __name__ == "__main__":
    main()
