"""Grade complete paired answers only after both models have been sealed."""

from __future__ import annotations

import argparse
from functools import lru_cache

from fieldtest import data as old_data
from prospect import capture, tasks

from . import data, report, run
from .decode import ARMS, STOPS


def counts(paths, targets, tokenizer, base=None):
    """Require a stop even in the whitespace sensitivity analysis."""
    exact, trimmed, texts = [], [], []
    stops = first = 0
    for response, value in zip(paths, targets, strict=True):
        stopped = response[-1] in STOPS
        first += response[0] == tokenizer.encode(value, add_special_tokens=False).ids[0]
        stops += stopped
        ids = response[:-1] if stopped else response
        valid = all(t < tokenizer.get_vocab_size() for t in ids)
        text = tokenizer.decode(ids, skip_special_tokens=False) if valid else ""
        exact.append(stopped and valid and text == value)
        trimmed.append(stopped and valid and text.strip() == value.strip())
        texts.append(text.strip() if stopped and valid else None)
    both = [a and b for a, b in zip(exact[::2], exact[1::2], strict=True)]
    both_t = sum(a and b for a, b in zip(trimmed[::2], trimmed[1::2], strict=True))
    equal = sum(
        a is not None and a == b for a, b in zip(texts[::2], texts[1::2], strict=True)
    )
    reference = both if base is None else base
    gains = sum(a and not b for a, b in zip(both, reference, strict=True))
    losses = sum(b and not a for a, b in zip(both, reference, strict=True))
    return [
        sum(both),
        both_t,
        sum(exact),
        sum(trimmed),
        stops,
        equal,
        first,
        gains,
        losses,
    ], both


@lru_cache(maxsize=1)
def get_tokenizer():
    from tokenizers import Tokenizer

    path = old_data.TOKENIZER
    if capture.sha(path) != old_data.TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer")
    return Tokenizer.from_file(str(path))


def totals(model, stamp, names, prior, answers):
    records, physical = [], {}
    tokenizer = get_tokenizer()
    for i, (name, pairs) in enumerate(zip(names, answers, strict=True)):
        record = run.read(model, i, stamp, name, prior)
        physical[name] = record["physical"]
        targets = [value for pair in pairs for value in pair]
        paths = record["paths"]
        baseline, both = counts(paths["base"], targets, tokenizer)
        for f, s, _ in run.schedules(name, prior):
            row = {"base": baseline}
            for arm in ARMS:
                row[arm] = counts(paths[f"{f}-{s}-{arm}"], targets, tokenizer, both)[0]
            records.append({"domain": name, "fold": f, "seed": s, "arms": row})
    return {
        "records": records,
        "physical": physical,
        "summary": report.summarize(records, prior, names),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    run.require_seal()
    names, prior = data.metadata()["domains"], old_data.metadata()["domains"]
    answers = data.load("grade")
    stamp = run.check()
    for model in run.MODELS:
        result = totals(model, stamp, names, prior, answers)
        buf = tasks.serialize(result)
        name = model + ".json"
        if args.check:
            if (run.PUBLIC / name).read_bytes() != buf:
                raise ValueError("New grades disagree with public results")
        else:
            run.write_once(run.OUT / name, buf)
        print(
            model,
            "checked minus frozen, both correct",
            result["summary"]["held"]["strict_both"]["checked_vs_base"],
        )


if __name__ == "__main__":
    main()
