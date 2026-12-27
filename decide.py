"""Dry-run a single proposed model update on past, labeled traffic.

Use one of the two published validation summaries, or supply paired counts
from a new evaluation. The calculation selects a policy, never edits files
or loads a model. See docs/decide.md.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDIES = ("readers", "banking")
LEAVE, CALL, WRITE = "leave", "call", "write"


def unit(x):
    if isinstance(x, Fraction):
        v = x
    else:
        string = str(x)
        if not re.fullmatch(
            r"(?:[0-9]{1,4}(?:\.[0-9]{0,18})?|\.[0-9]{1,18})(?:[eE][-+]?[0-9]{1,2})?", string
        ):
            raise ValueError("Expected a decimal probability")
        v = Fraction(string)
    if not 0 <= v <= 1:
        raise ValueError("Use a number from 0 to 1")
    return v


@dataclass(frozen=True)
class Counts:
    total: int
    fixed: int
    broken: int

    def __post_init__(self):
        fields = (self.total, self.fixed, self.broken)
        if (
            any(type(x) is not int or x < 0 for x in fields)
            or self.total == 0
            or self.fixed + self.broken > self.total
        ):
            raise ValueError("Expected positive total and feasible, nonnegative paired counts")

    @property
    def gain(self):
        return Fraction(self.fixed - self.broken, self.total)


def records(row):
    n, groups = row["rows"], row["groups"]
    if type(n) is not int or type(groups) is not int or groups < 2:
        raise ValueError("Invalid population")
    return Counts(total=n, **row["own"]), Counts(total=n * (groups - 1), **row["others"])


def compare(matching, other, share=0.5, coverage=0.75, false_calls=0, cost=0):
    """Return exact expected changes in utility. Rates and cost are unit fractions."""
    q, c, f, t = map(unit, (share, coverage, false_calls, cost))
    a, b = matching.gain, other.gain
    calls = q * c + (1 - q) * f
    utility = {
        LEAVE: Fraction(0),
        CALL: q * c * a + (1 - q) * f * b - t * calls,
        WRITE: q * a + (1 - q) * b,
    }
    # Exact ties prefer no change, then the reversible local tool.
    best = max(utility, key=utility.get)
    return best, utility, calls


def run(args):
    outcome = None
    if args.match_counts is None and args.other_counts is None:
        path = ROOT / "results" / "reader"
        lock = json.loads((path / "placement_lock.json").read_bytes())
        source = lock["validation"][args.study]["scores"]
        match, other = records(source)
        label = args.study + " validation"
        if args.check:
            test = json.loads((path / "placement.json").read_bytes())
            outcome = records(test[args.study])
    else:
        if args.match_counts is None or args.other_counts is None:
            raise ValueError("Supply both --match-counts and --other-counts")
        if args.check or args.study is not None:
            raise ValueError("Don't mix custom counts and built-in studies")
        match = Counts(*args.match_counts)
        other = Counts(*args.other_counts)
        label = "custom paired counts"
    knobs = (args.share, args.coverage, args.false_calls, args.cost)
    best, utilities, calls = compare(match, other, *knobs)
    result = dict(
        evidence=label,
        matching_pp=float(match.gain * 100),
        other_pp=float(other.gain * 100),
        calls_if_local=float(calls),
        utility_pp={k: float(v * 100) for k, v in utilities.items()},
        selected=best,
    )
    if outcome:
        _, test_results, _ = compare(*outcome, *knobs)
        result["replay_pp"] = {k: float(v * 100) for k, v in test_results.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES)
    parser.add_argument("--match-counts", nargs=3, metavar=("TOTAL", "FIXED", "BROKEN"), type=int)
    parser.add_argument("--other-counts", nargs=3, metavar=("TOTAL", "FIXED", "BROKEN"), type=int)
    parser.add_argument("--share", type=unit, default="0.5", help="Fraction of matching traffic")
    parser.add_argument(
        "--coverage", type=unit, default="0.75", help="Call rate on matching traffic"
    )
    parser.add_argument(
        "--false-calls", type=unit, default="0", help="Call rate outside that group"
    )
    parser.add_argument(
        "--cost", type=unit, default="0", help="Cost of one call in correct-answer units"
    )
    parser.add_argument(
        "--check", action="store_true", help="Show recorded test performance after selection"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.study is None and args.match_counts is None and args.other_counts is None:
        args.study = "readers"
    try:
        result = run(args)
    except (ValueError, TypeError, OSError, KeyError) as e:
        parser.error(str(e))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    print("Evidence       ", result["evidence"])
    print(f"Matching group  {result['matching_pp']:+.3f} pp")
    print(f"Elsewhere       {result['other_pp']:+.3f} pp")
    print(f"Local call rate {result['calls_if_local']:.2%}")
    for key, value in result["utility_pp"].items():
        print(f"{key.title():16}{value:+.3f} pp")
    print("Point estimate ", result["selected"].upper())
    if "replay_pp" in result:
        print(
            "Test replay    ", ", ".join(f"{k} {v:+.3f} pp" for k, v in result["replay_pp"].items())
        )
    print("Changes are relative to leaving the model alone. Small differences can be noise.")
    print("Dry run only. No weights changed.")


if __name__ == "__main__":
    main()
