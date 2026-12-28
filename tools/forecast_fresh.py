"""Run the frozen delayed-write and random-gate predictors with a shared model cache.

The methods also have standalone CLIs. This runner only shares upstream features.
It never reads the fresh grading targets or grades an arm. Run from the project root.
"""

import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from direct.run import atomic_npz  # noqa: E402
from gateluck import run as random_gate  # noqa: E402
from probation import predict as base  # noqa: E402
from prospect import large, pace, plan, predict, registration, scale, tasks  # noqa: E402
from prospect.decide import Voter  # noqa: E402


def forecast(model, assets):
    start = time.monotonic()
    spec_id = base.checked()
    random_gate.checked()
    engine = scale if model == "large" else predict.engine(model)
    original = base.get_original(model, 0)
    previous = (
        large.fingerprint()
        if model == "large"
        else predict.fingerprint(model, "cuda", registration.check())
    )
    if previous != original["stamp"].item():
        raise ValueError("Use original feature set")
    m = engine.start(assets, "cuda")
    pace.throttle(m)
    voter = Voter(m)
    norm = float(m.weight.double().norm())
    if norm != float(original["norm"]):
        raise ValueError("Different model")
    limit = 0.02 * norm / np.linalg.norm(voter.axis)
    budget = 0.01 * norm
    print(model, "capturing new inputs", flush=True)
    x, y, q, stamp = base.banks(
        m, model, engine, tasks.hashed([spec_id, model, previous])
    )
    print(model, len(q), "fresh tasks", stamp, flush=True)
    for k, spec in enumerate(plan.runs(), 1):
        dest = base.path(model, k)
        ref = base.get_original(model, k)["decisions"][
            plan.TRAJECTORIES.index("checked")
        ]
        if not dest.exists():
            fields = base.episode(spec, x, y, q, limit, budget, voter, ref)
            if not m.restored():
                raise RuntimeError("Unrestored checkpoint")
            atomic_npz(dest, **fields, stamp=stamp, index=k)
        data = base.unpack(dest)
        if (
            data["stamp"].item() != stamp
            or int(data["index"]) != k
            or not np.array_equal(data["paths"][0, :, :10], ref)
        ):
            raise ValueError("Bad forecast file")
        random_gate.predict_one(model, voter, x, y, q, limit, budget, stamp, k, spec)
        if not m.restored():
            raise RuntimeError("Unrestored checkpoint")
        print(
            model,
            k,
            "of 80, seconds",
            round(time.monotonic() - start, 2),
            voter.features.cache_info(),
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=base.MODELS)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    args = cli.parse_args()
    forecast(args.model, args.assets)
