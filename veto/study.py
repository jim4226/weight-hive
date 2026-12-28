"""Register the history comparison before scoring the third windows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch
from articles import features, study as old
from direct.run import Machine
from hive.intent_data import digest
from scope.study import write_new
from dose import study as prior
from . import engine, outcome, source, rules

ROOT = prior.ROOT
DIR = Path("cache/veto")
RESULT = Path("runs/veto/summary.json")
SHARDS = DIR / "evaluation"
PUBLIC = ROOT / "results/veto/lock.json"
BATCH = 18
ORDER = 90313
COUNTS = dict(manuals=111, articles=277)
FILES = ("design.md", "study.py", "engine.py", "outcome.py", "source.py", "rules.py")


def protocol():
    if json.loads(prior.PUBLIC.read_bytes()) != prior.protocol():
        raise ValueError("Prior size protocol drift")
    return dict(
        files={f: digest(ROOT / "veto" / f) for f in FILES},
        dose=digest(prior.PUBLIC),
        earlier_result=digest(prior.PUBLIC.parent / "summary.json"),
        model=old.REVISION,
        sources=[source.manuals.ARCHIVE_SHA, source.prose.ARCHIVE_SHA],
        counts=COUNTS,
        per_domain=BATCH,
        permutation=source.SEED,
        request_seed=ORDER,
        bootstrap=outcome.SEED,
        draws=outcome.DRAWS,
        cutoff=rules.THRESHOLD,
        confidence=rules.CERTAINTY,
        chunk=engine.BLOCK,
        start=source.START,
        methods=outcome.METHODS,
        paired=[list(x) for x in outcome.PAIRS],
    )


def freeze():
    if SHARDS.exists() or RESULT.exists():
        raise FileExistsError("Freeze before evaluating")
    DIR.mkdir(parents=True, exist_ok=True)
    write_new(DIR / "lock.json", protocol())
    print("Locked", digest(DIR / "lock.json"))


def main(args):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    inputs = json.loads(PUBLIC.read_bytes())
    if inputs != protocol():
        raise ValueError("Different inputs")
    rt = Machine(args.assets, args.device, old.pacer(args))
    vocab = features.Vocabulary(rt)
    groups, counts = source.select(rt.tokenizer, BATCH)
    if counts != COUNTS or len(vocab.ids) != 151665:
        raise RuntimeError("Source or tokenizer changed")
    metadata = dict(lock=digest(PUBLIC), torch=str(torch.__version__), device=args.device)
    by_domain = {k: [] for k in outcome.DOMAINS}
    SHARDS.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    # Alternate the domains. Each shuffle is independent of earlier jobs.
    for i in range(BATCH):
        for j, domain in enumerate(outcome.DOMAINS):
            path = SHARDS / f"{domain}-{i:02}.json"
            desc = dict(**metadata, domain=domain, index=i, seed=ORDER + j * 1000 + i)
            if not path.exists():
                record = engine.measure(rt, vocab, groups[domain][i], desc["seed"])
                tmp = path.with_suffix(".part")
                write_new(tmp, dict(**desc, record=record))
                tmp.rename(path)
            sample = json.loads(path.read_bytes())
            if any(sample[k] != v for k, v in desc.items()):
                raise ValueError("Attempted to resume a different experiment")
            by_domain[domain].append(sample["record"])
            print(
                f"{i * 2 + j + 1} / {2 * BATCH} groups   {time.perf_counter() - start:.1f}s",
                flush=True,
            )
    if inputs != protocol() or metadata["lock"] != digest(PUBLIC) or not rt.restored():
        raise RuntimeError("Changed inputs or model")
    totals = outcome.report(by_domain, rules.THRESHOLD)
    data = dict(**metadata, restored=True, summary=totals, groups=by_domain)
    RESULT.parent.mkdir(exist_ok=True, parents=True)
    with RESULT.open("xb") as f:
        f.write(json.dumps(data, allow_nan=False, separators=(",", ":")).encode() + b"\n")
    print(RESULT, digest(RESULT), totals["all"]["contrasts"]["revisit_over_preview"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "score"))
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument("--pause", type=float, default=0)
    cli.add_argument("--thermal", action="store_true")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        main(args)
