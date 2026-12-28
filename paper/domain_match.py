"""Exploratory paired-domain contrasts from the public aggregate tables only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "paper/domain_match.json"
SEED = 173918
ARMS = ("checked", "count", "share")
N = 15


def read(path):
    return json.loads((ROOT / path).read_bytes())


def gains(model, arm):
    """Use identical 15 domains, histories, original field descriptions and frozen controls."""
    prior = read("fieldtest/inputs.json")["domains"]
    new = read("paired/inputs.json")["domains"]
    names = sorted(set(prior) & set(new))
    if len(names) != N or set(prior) - set(names) != {"Travel"}:
        raise ValueError("Different domain intersection")
    one = read(f"results/fieldtest/{model}.json")["records"]
    two = read(f"results/paired/{model}.json")["records"]
    draws = {}
    for d in names:
        index = prior.index(d)
        fold = index % 4
        words = {r["seed"]: r["policies"] for r in one if r["fold"] == fold}
        replies = {
            r["seed"]: r["arms"] for r in two if r["fold"] == fold and r["domain"] == d
        }
        if not set(words) == set(replies) == set(range(4)):
            raise ValueError("Unmatched histories")
        token = full = both = 0
        for i in range(4):
            choices = words[i]
            pairs = replies[i]

            token += (
                choices[arm]["new"][0][-1][index // 4]
                - choices["base"]["new"][0][-1][index // 4]
            )
            full += pairs[arm][2] - pairs["base"][2]
            both += pairs[arm][0] - pairs["base"][0]
        draws[d] = [token, full, both]
    return draws


def summarize(g, draws):
    # 32 one-token questions and 32 separate generated replies per domain,
    # grouped into 16 pairs per seed. Put all differences in units of 1/128.
    rows = [(a, b, 2 * c, b - a, 2 * c - a) for a, b, c in g.values()]
    names = ("word", "reply", "both", "reply_minus_word", "both_minus_word")
    out = {}
    for key, vals in zip(names, zip(*rows, strict=True), strict=True):
        est = 100 * sum(vals) / (N * 128)
        totals = sorted(sum(map(vals.__getitem__, ix)) for ix in draws)

        def pct(n, totals=totals):
            a, b = divmod((len(totals) - 1) * n, 40)
            return round(
                100 * ((40 - b) * totals[a] + b * totals[a + 1]) / (40 * N * 128), 5
            )

        out[key] = {"delta": round(est, 5), "interval": [pct(1), pct(39)]}
    return {"counts": g, "estimates": out}


def create():
    rng = Random(SEED)
    draws = [rng.choices(range(N), k=N) for _ in range(10000)]
    return {
        model: {arm: summarize(gains(model, arm), draws) for arm in ARMS}
        for model in ("large", "qwen")
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    record = create()
    buf = (json.dumps(record, sort_keys=True, indent=2) + "\n").encode()
    if args.check:
        if TARGET.read_bytes() != buf:
            raise ValueError("Different matched contrasts")
    else:
        TARGET.write_bytes(buf)
    for k, r in record.items():
        print(
            k,
            "matched domains, complete reply minus one-word gain",
            r["checked"]["estimates"]["reply_minus_word"],
        )


if __name__ == "__main__":
    main()
