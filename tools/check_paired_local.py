"""Check the paired grade against the user's own sealed, local model generations.

The public, offline check is tools/audit_paired.py. This second implementation
caches decoding by token sequence and uses sets of hits to check the original
grader's results without paying the cost of per-token vocabulary lookup.
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fieldtest import data as earlier
from paired import data, report, run
from prospect import capture, tasks


def compare(paths, gold, first, decode):
    if len(gold) != 32 or len(first) != len(gold) or len(paths) != len(gold):
        raise ValueError("Expected 16 pairs")
    replies = [decode(tuple(p)) for p in paths]
    exact = {j for j, x in enumerate(replies) if x == gold[j]}
    stripped = {
        j
        for j, x in enumerate(replies)
        if x is not None and x.strip() == gold[j].strip()
    }

    def pairs(hits):
        return {i for i in range(16) if 2 * i in hits and 2 * i + 1 in hits}

    same = sum(
        a is not None and b is not None and a.strip() == b.strip()
        for a, b in zip(replies[0::2], replies[1::2], strict=True)
    )
    both = pairs(exact)
    metrics = [
        len(both),
        len(pairs(stripped)),
        len(exact),
        len(stripped),
        sum(seq[-1] in (151643, 151645) for seq in paths),
        same,
        sum(seq[0] == ans for ans, seq in zip(first, paths, strict=True)),
    ]
    return both, metrics


def compute(key, tokenizer):
    run.require_seal()
    stamp = run.check()
    vocab_size = tokenizer.get_vocab_size()

    @cache
    def decode(seq):
        if seq[-1] not in (151643, 151645) or max(seq) >= vocab_size:
            return None
        return tokenizer.decode(list(seq[:-1]), skip_special_tokens=False)

    names = data.metadata()["domains"]
    prior = earlier.metadata()["domains"]
    rows, checks = [], {}
    for i, (domain, groups) in enumerate(zip(names, data.load("grade"), strict=True)):
        rec = run.read(key, i, stamp, domain, prior)
        checks[domain] = rec["physical"]
        gold = [v for pair in groups for v in pair]
        first = [tokenizer.encode(v, add_special_tokens=False).ids[0] for v in gold]
        baseline, stats = compare(rec["paths"]["base"], gold, first, decode)
        for f, s, _ in run.schedules(domain, prior):
            arms = {"base": stats + [0, 0]}
            for tag in ("checked", "count", "share"):
                answers = rec["paths"][f"{f}-{s}-{tag}"]
                both, metrics = compare(answers, gold, first, decode)
                arms[tag] = metrics + [len(both - baseline), len(baseline - both)]
            rows.append({"domain": domain, "fold": f, "seed": s, "arms": arms})
    return {
        "records": rows,
        "physical": checks,
        "summary": report.summarize(rows, prior, names),
    }


def main():
    from tokenizers import Tokenizer

    if capture.sha(earlier.TOKENIZER) != earlier.TOKENIZER_SHA:
        raise ValueError("Unexpected tokenizer")
    tok = Tokenizer.from_file(str(earlier.TOKENIZER))
    for key in run.MODELS:
        result = compute(key, tok)
        if tasks.serialize(result) != (run.PUBLIC / (key + ".json")).read_bytes():
            raise ValueError("Different grades for " + key)
        print(key, "verified paired scores against sealed local completions.")


if __name__ == "__main__":
    main()
