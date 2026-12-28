"""Version all decisions that precede the outcomes, separately from the score code."""

import argparse
import json
from . import design as d

# Everything that selects treatment, data and study endpoints.
FILES = (
    "replaycheck/PROTOCOL.md", "replaycheck/sources.py", "replaycheck/design.py",
    "replaycheck/calibrate.py", "replaycheck/capture.py", "replaycheck/lock.py",
    "results/replaycheck/calibration.json", "results/replaycheck/tasks.json",
    "results/prospect/protocol.json", "results/prospect/tasks.json",
    "prospect/tasks.py", "prospect/stream.py", "prospect/decide.py", "prospect/edit.py",
    "prospect/capture.py", "prospect/replica.py", "prospect/second.py", "prospect/scale.py",
    "prospect/physical.py", "direct/run.py", "hive/online_data.py", "hive/extract.py",
)


def record():
    meta = json.loads((d.OUT / "tasks.json").read_bytes())
    if len(meta["tasks"]) != d.FAMILIES:
        raise ValueError("Cohort mismatch")
    return dict(version=d.VERSION, authorship="See manuscript for AI disclosure",
                study_base="b7b9c429f5e0e0d3c2a50fe1069d95c9626e05f6",
                models=d.MODELS, arms=d.ARMS, primary=d.PRIMARY,
                schedule=d.hashcode(list(d.runs())),
                registered={p: d.digest(p) for p in FILES})


def verify():
    if d.PAPER.read_bytes() != d.data(record()):
        raise ValueError("Protocol changed")
    return d.digest(d.PAPER)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    if args.register:
        with d.PAPER.open("xb") as f:
            f.write(d.data(record()))
    print("Protocol", verify())


if __name__ == "__main__":
    main()
