"""Stage a fresh, local reproduction using the pinned tasks. Never change public results."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from . import plan

STAGES = ("fetch", "capture", "predict", "replay", "seal", "grade", "plain")


def run(*cmd):
    command = [sys.executable, "-B", "-u", "-m", *map(str, cmd)]
    print("Running", " ".join(command[3:]), flush=True)
    subprocess.run(command, check=True)


def models(root):
    from hive.intent_data import BASE_URL, MODEL_DIR, MODEL_FILES, fetch

    for name, digest in MODEL_FILES.items():
        fetch(BASE_URL + name, root / MODEL_DIR / name, digest)
    run("prospect.second", "fetch", "--assets", root)
    run("prospect.scale", "fetch", "--assets", root)


def stage(args):
    if not plan.LOCK.exists():
        raise ValueError("Run from the repository root")
    paired = plan.OUTPUT / "local-pairs-commitment.json"
    primary = plan.OUTPUT / "local-commitment.json"
    extra = plan.OUTPUT / "local-scale-commitment.json"
    if args.stage == "fetch":
        models(args.assets)
        run("prospect.fetch")
        run("prospect.tasks")
        return
    os.environ.update(
        USE_TF="0",
        USE_FLAX="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    flags = ("--device", "cuda", "--assets", args.assets)
    if args.stage == "capture":
        run("prospect.registration")
        for name in ("capture", "second", "scale"):
            run("prospect." + name, "study", *flags)
    elif args.stage == "predict":
        for name in plan.MODELS:
            run("prospect.demos", name, *flags)
            run("prospect.predict", name, *flags)
        for phase in ("demo", "predict"):
            run("prospect.large", phase, "--assets", args.assets)
        for name in (*plan.MODELS, "large"):
            run("prospect.paired_predict", "predict", "--model", name, "--assets", args.assets)
    elif args.stage == "replay":
        for name in plan.MODELS:
            run("prospect.physical", name, *flags)
        run("prospect.scale_check", *flags)
    elif args.stage == "seal":
        plan.OUTPUT.mkdir(exist_ok=True, parents=True)
        run("prospect.seal", "--out", primary)
        run("prospect.large", "seal", "--commitment", extra)
        run("prospect.paired_predict", "seal", "--commitment", paired)
    elif args.stage == "plain":
        run("prospect.plain_sources", "--assets", args.assets, "--fetch")
        run("prospect.plain", "--assets", args.assets, "--primary", primary, "--paired", paired)
    elif args.stage == "grade":
        run("prospect.paired_predict", "verify", "--commitment", paired)
        run("prospect.grade", "--commitment", primary, "--scale", extra)
        for name in (*plan.MODELS, "large"):
            run("prospect.analysis", name)
        run("prospect.paired_grade", "--commitment", paired, "--primary", primary, "--large", extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    stage(parser.parse_args())
