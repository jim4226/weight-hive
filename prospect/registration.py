"""Record the analysis plan and implementation before running the decision streams."""

import argparse
import json
from pathlib import Path

from . import plan, tasks
from .capture import sha

COHORT = plan.PUBLIC / "cohort.json"
METHODS = (
    "protocol.md",
    "plan.py",
    "demos.py",
    "replica.py",
    "second.py",
    "pace.py",
    "edit.py",
    "decide.py",
    "stream.py",
    "teacher.py",
    "predict.py",
    "registration.py",
    "seal.py",
    "pilot.py",
)


def protocol():
    locked = json.loads(COHORT.read_bytes())["files"]
    if locked != {k: sha(Path(k)) for k in locked}:
        raise ValueError("Cohort changed")
    files = [COHORT, Path("hive/live_check.py")] + [Path("prospect") / p for p in METHODS]
    return dict(
        version=plan.VERSION,
        cohort_commit="98ae5c9b0abaf4498e01052ecef9f4263aeff323",
        models=plan.MODELS,
        policies=plan.POLICIES,
        checkpoints=plan.CHECKS,
        schedules=tasks.hashed(list(plan.runs())),
        files={p.as_posix(): sha(p) for p in files},
    )


def check():
    if plan.LOCK.read_bytes() != tasks.serialize(protocol()):
        raise ValueError("Protocol or registered method changed")
    return sha(plan.LOCK)


def lock():
    data = tasks.serialize(protocol())
    with plan.LOCK.open("xb") as out:
        out.write(data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    if p.parse_args().write:
        lock()
    print(check())
