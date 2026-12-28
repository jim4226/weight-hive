"""Post hoc spelling sensitivity of the original one-word accuracy. No changes to learning."""

from __future__ import annotations

import argparse
import json
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fieldtest.report import _estimate

TARGET = ROOT / "paper/spelling.json"
ARMS = ("base", "checked", "count", "share")
MODELS = ("large", "qwen")


def grade():
    from tokenizers import Tokenizer

    from fieldtest import data, engine, run
    from prospect import capture

    run.require_seal()
    stamp = run.check()
    if capture.sha(data.TOKENIZER) != data.TOKENIZER_SHA:
        raise ValueError("Wrong tokenizer")
    tokenizer = Tokenizer.from_file(str(data.TOKENIZER))
    targets = data.load("grade")

    @cache
    def text(idx):
        if not 0 <= idx < tokenizer.get_vocab_size():
            return ""
        return tokenizer.decode([idx], skip_special_tokens=False)

    tables = {}
    for model in MODELS:
        rows = {k: [[0, 0, 0] for _ in range(16)] for k in ARMS}
        for f, s, o in engine.schedules():
            result = run.load_prediction(model, stamp, f, s, o)
            for key in ARMS:
                pred = result["policies"][key]["new"][0][-1]
                for guesses, d in zip(pred, run.held_ids(f), strict=True):
                    for y, g in zip(guesses, targets[d], strict=True):
                        reply, truth = text(y).strip(), text(g)
                        rows[key][d][0] += y == g
                        rows[key][d][1] += reply == truth
                        rows[key][d][2] += reply.casefold() == truth.casefold()
        tables[model] = rows
    return tables


def verify(model, rows):
    official = json.loads((ROOT / f"results/fieldtest/{model}.json").read_bytes())[
        "records"
    ]
    if set(rows) != set(ARMS):
        raise ValueError("Wrong conditions")
    for name, arms in rows.items():
        old = [0] * 16
        for row in official:
            before = row["policies"][name]["new"][0][-1]
            for i, hits in zip(range(row["fold"], 16, 4), before, strict=True):
                old[i] += hits
        for (strict, spaces, folded), expected in zip(arms, old, strict=True):
            if not (
                all(type(v) is int for v in (strict, spaces, folded))
                and 0 <= expected == strict <= spaces <= folded <= 128
            ):
                raise ValueError("Invalid spelling counts")
    for i, label in enumerate(("strict", "trim", "trim+casefold")):
        diffs = tuple(
            y[i] - x[i] for y, x in zip(rows["checked"], rows["base"], strict=True)
        )
        print(model, label, "change, lower, upper", _estimate(diffs, 128))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--grade",
        action="store_true",
        help="Read local sealed token outputs and labels",
    )
    args = cli.parse_args()
    rows = grade() if args.grade else json.loads(TARGET.read_bytes())
    if set(rows) != set(MODELS):
        raise ValueError("Unexpected models")
    for model in MODELS:
        verify(model, rows[model])
    if args.grade:
        buf = (json.dumps(rows, sort_keys=True, separators=(",", ":")) + "\n").encode()
        if TARGET.exists():
            if TARGET.read_bytes() != buf:
                raise ValueError("Local spelling scores differ")
        else:
            with TARGET.open("xb") as out:
                out.write(buf)


if __name__ == "__main__":
    main()
