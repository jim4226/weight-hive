"""Lock or evaluate the four-stream online weight experiment."""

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
from veto import study as prior
from . import engine, memory as mem, outcome, source

ROOT = prior.ROOT
DIR = Path("cache/pulse")
RESULT = Path("runs/pulse/summary.json")
SHARDS = DIR / "evaluation"
PUBLIC = ROOT / "results/pulse/lock.json"
BATCH = 21
COUNTS = dict(manuals=86, articles=232)
FILES = ("design.md", "source.py", "engine.py", "study.py", "memory.py", "outcome.py")


def protocol():
    if json.loads(prior.PUBLIC.read_bytes()) != prior.protocol():
        raise ValueError("Prior experiment changed")
    return dict(
        files={f: digest(ROOT / "pulse" / f) for f in FILES},
        veto=digest(prior.PUBLIC),
        earlier_result=digest(prior.PUBLIC.parent / "summary.json"),
        model=old.REVISION,
        sources=[source.manuals.ARCHIVE_SHA, source.prose.ARCHIVE_SHA],
        counts=COUNTS,
        per_domain=BATCH,
        permutation=source.SEED,
        start=source.START,
        window=mem.WINDOW,
        rate=mem.RATE,
        share=mem.CACHE_MASS,
        beta=mem.SHARPNESS,
        batch=engine.WIDTH,
        bootstrap=outcome.SEED,
        draws=outcome.DRAWS,
        methods=outcome.METHODS,
        paired=[list(x) for x in outcome.PAIRS],
    )


def freeze():
    if SHARDS.exists() or RESULT.exists():
        raise FileExistsError("Freeze before scoring")
    DIR.mkdir(parents=True, exist_ok=True)
    write_new(DIR / "lock.json", protocol())
    print("Locked", digest(DIR / "lock.json"))


def main(args):
    if RESULT.exists():
        raise FileExistsError(RESULT)
    inputs = json.loads(PUBLIC.read_bytes())
    if inputs != protocol():
        raise ValueError("Inputs do not match the registered plan")
    rt = Machine(args.assets, args.device, old.pacer(args))
    vocab = features.Vocabulary(rt)
    groups, counts = source.select(rt.tokenizer, BATCH)
    if counts != COUNTS or len(vocab.ids) != 151665:
        raise RuntimeError("Source or tokenizer changed")
    metadata = dict(lock=digest(PUBLIC), torch=str(torch.__version__), device=args.device)
    by_domain = {k: [] for k in outcome.DOMAINS}
    checks = {k: [] for k in outcome.DOMAINS}
    SHARDS.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    w = engine.WIDTH
    if BATCH % w:
        raise RuntimeError("Incomplete batch")
    for i in range(0, BATCH, w):
        for j, domain in enumerate(outcome.DOMAINS):
            path = SHARDS / f"{domain}-{i:02}.json"
            desc = dict(**metadata, domain=domain, index=i)
            if not path.exists():
                record = engine.measure(rt, vocab, groups[domain][i : i + w])
                tmp = path.with_suffix(".part")
                write_new(tmp, dict(**desc, record=record))
                tmp.rename(path)
            sample = json.loads(path.read_bytes())
            if any(sample[k] != v for k, v in desc.items()):
                raise ValueError("Attempted to resume a different experiment")
            data = sample["record"]
            if len(data["rows"]) != w * 2:
                raise ValueError("Wrong number of rows")
            by_domain[domain].extend(
                dict(reset=a, full=b)
                for a, b in zip(data["rows"][:w], data["rows"][w:], strict=True)
            )
            checks[domain].append(data["checks"])
            print(
                f"{i * 2 + (j + 1) * w} / {2 * BATCH} groups in both modes   {time.perf_counter() - start:.1f}s",
                flush=True,
            )
    if inputs != protocol() or metadata["lock"] != digest(PUBLIC) or not rt.restored():
        raise RuntimeError("Changed inputs or model")
    totals = outcome.report(by_domain)
    data = dict(**metadata, restored=True, summary=totals, groups=by_domain, checks=checks)
    RESULT.parent.mkdir(exist_ok=True, parents=True)
    with RESULT.open("xb") as f:
        f.write(json.dumps(data, allow_nan=False, separators=(",", ":")).encode() + b"\n")
    print(RESULT, digest(RESULT), totals["full"]["all"]["contrasts"]["call_over_write"])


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
