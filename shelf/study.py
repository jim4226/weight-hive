"""Lock, resume and publish disjoint six-manual experiments."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from articles import features, study as prior
from blind import study as earlier
from direct.run import Machine
from hive.intent_data import digest
from scope.study import write_new
from . import engine, score, source

ROOT = earlier.ROOT
CACHE = source.PATH.parent
LOCAL = CACHE / "lock.json"
PUBLIC = ROOT / "results/shelf/lock.json"
SHARDS = CACHE / "evaluation"
OUT = Path("runs/shelf/summary.json")
ORDER = 78732
SOURCES = (
    "source.md",
    "design.md",
    "source.py",
    "engine.py",
    "place.py",
    "policy.py",
    "text.py",
    "live.py",
    "score.py",
    "study.py",
)
# One number per gate from the already-frozen article comparison.
# No classifier parameters or new calibration data are required.
RULES = {
    "weights": {"chosen": "activation", "thresholds": {"activation": 0.77224678647902}},
    "text": {"chosen": "probe", "thresholds": {"probe": 0.40286773571748313}},
}


def fingerprint():
    earlier_record = json.loads(earlier.PUBLIC.read_bytes())
    prior.verify_lock(earlier.OLD)
    if earlier_record["old_lock"] != digest(earlier.OLD):
        raise ValueError("Earlier article protocol changed")
    for k, sha in earlier_record["inputs"]["files"].items():
        if digest(ROOT / k) != sha:
            raise ValueError("Earlier data or gate code changed")
    names = tuple("shelf/" + k for k in SOURCES) + (
        "direct/run.py",
        "hive/live_check.py",
        "hive/extract.py",
        "hive/intent_data.py",
    )
    return dict(
        files={name: digest(ROOT / name) for name in names},
        old_lock=digest(earlier.PUBLIC),
        model=prior.REVISION,
        manuals=source.ARCHIVE_SHA,
        eligible=201,
        groups=33,
        manual_order=source.SEED,
        request_order=ORDER,
        targets=96,
        queries_per_group=12,
        live_groups=2,
        rules=RULES,
        step=engine.STEP,
        draws=score.DRAWS,
        seed=score.SEED,
    )


def freeze():
    if SHARDS.exists() or OUT.exists():
        raise FileExistsError("Freeze before evaluating")
    # This optional provenance check requires the original fitted files.
    fitted = earlier.check(json.loads(earlier.PUBLIC.read_bytes()))
    for name, spec in RULES.items():
        rule = spec["chosen"]
        if (
            fitted[name]["chosen"] != rule
            or spec["thresholds"][rule] != fitted[name]["thresholds"][rule]
        ):
            raise ValueError("The earlier gates differ from these cutoffs")
    CACHE.mkdir(parents=True, exist_ok=True)
    write_new(LOCAL, fingerprint())
    print("Frozen", digest(LOCAL))


def run(args):
    plan = json.loads(args.lock.read_bytes())
    if plan != fingerprint():
        raise ValueError("Method changed")
    if OUT.exists():
        raise FileExistsError(OUT)
    stamp = digest(args.lock)
    meta = dict(lock=stamp, torch=str(torch.__version__), device=args.device)
    runtime = Machine(args.assets, args.device, prior.pacer(args))
    vocab = features.Vocabulary(runtime)
    groups, n = source.select(runtime.tokenizer)
    if n != plan["eligible"] or len(groups) != plan["groups"] or len(vocab.ids) != 151665:
        raise ValueError("Different release, selection or tokenizer")
    SHARDS.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    rows = []
    for i, group in enumerate(groups):
        path = SHARDS / f"{i:03}.json"
        if not path.exists():
            row = engine.experiment(
                runtime, vocab, group, ORDER + i, RULES, check_live=i < plan["live_groups"]
            )
            tmp = path.with_suffix(".part")
            write_new(tmp, dict(**meta, index=i, row=row))
            tmp.rename(path)
        cell = json.loads(path.read_bytes())
        if cell["index"] != i or any(cell[k] != v for k, v in meta.items()):
            raise ValueError("Cannot mix shards from different runs")
        rows.append(cell["row"])
        print(
            f"Shelf {i + 1} / {len(groups)}   {time.perf_counter() - start:.1f}s elapsed",
            flush=True,
        )
    if plan != fingerprint() or digest(args.lock) != stamp or not runtime.restored():
        raise RuntimeError("Model or study changed")
    summary = score.report(rows)
    payload = dict(**meta, restored=True, summary=summary, rows=rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("xb") as f:
        f.write(json.dumps(payload, allow_nan=False, separators=(",", ":")).encode() + b"\n")
    print(OUT, digest(OUT), summary["comparisons"]["chosen_over_simple"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("freeze", "score"))
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--pause", type=float, default=0.0)
    cli.add_argument("--thermal", action="store_true")
    cli.add_argument("--lock", type=Path, default=PUBLIC)
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        run(args)
