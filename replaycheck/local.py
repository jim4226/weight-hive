"""Write a replication to runs/replaycheck. Keep the publication immutable."""

import argparse
from pathlib import Path
import shutil
import sys

from . import design as d, lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("seal", "grade", "verify", "stats", "physical"))
    parser.add_argument("--model", choices=d.MODELS)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    args = parser.parse_args()
    if args.phase == "physical" and args.model is None:
        parser.error("supply --model for installation checks")
    lock.verify()
    # Lock and thresholds are still read from the original release.
    destination = Path("runs/replaycheck")
    destination.mkdir(parents=True, exist_ok=True)
    mirror = destination / "tasks.json"
    if not mirror.exists():
        shutil.copyfile(d.OUT / "tasks.json", mirror)
    if mirror.read_bytes() != (d.OUT / "tasks.json").read_bytes():
        raise ValueError("Local data selection differs")
    d.OUT = destination
    lock.verify()
    sys.argv[:] = ["replaycheck.local"]
    if args.phase == "seal":
        from . import seal
        seal.check(write=True)
    elif args.phase == "grade":
        from . import grade
        grade.main()
    elif args.phase == "verify":
        from . import verify
        verify.main()
    elif args.phase == "stats":
        from . import stats
        sys.argv += ["--write"]
        stats.main()
    else:
        from . import physical
        sys.argv += [args.model, "--record", "--assets", str(args.assets)]
        physical.main()


if __name__ == "__main__":
    main()
