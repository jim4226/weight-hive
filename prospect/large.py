"""Repeat the locked decision logic at 1.5B without changing the original plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from . import capture, demos, pace, plan, predict, registration, scale, seal, tasks
from .decide import Voter

LOCK = plan.PUBLIC / "scale.json"
SEAL = plan.PUBLIC / "large-commitment.json"
DEMO = demos.FOLDER / "large.npy"


def record():
    files = [Path("prospect") / f for f in ("scale.md", "scale.py", "large.py")]
    return tasks.serialize(
        dict(
            protocol=registration.check(),
            model=scale.MODEL,
            revision=scale.REVISION,
            files={p.as_posix(): capture.sha(p) for p in files},
        )
    )


def check():
    if record() != LOCK.read_bytes():
        raise ValueError("Scale supplement changed")
    return capture.sha(LOCK)


def fingerprint():
    return tasks.hashed(
        [
            check(),
            "large",
            "cuda",
            capture.sha(DEMO),
            *[capture.sha(scale.name(i)) for i in plan.STUDY],
        ]
    )


def demonstrations(assets):
    stamp = check()
    if DEMO.exists():
        demos.read(DEMO)
        return
    demos.FOLDER.mkdir(exist_ok=True, parents=True)
    tmp = demos.FOLDER / f".large-{stamp}.npy"
    out = list(demos.read(tmp, partial=True)) if tmp.exists() else []
    unit, y = tasks.load("inputs"), tasks.load("practice")
    m = scale.start(assets, "cuda")
    pace.throttle(m)
    with m.torch.inference_mode():
        for i in plan.STUDY[len(out) :]:
            out.append(demos.predict(m, unit[i], y[i][:16], 12))
            m.restored()
            with TemporaryDirectory(dir=demos.FOLDER) as d:
                f = Path(d) / "part.npy"
                np.save(f, np.stack(out), allow_pickle=False)
                f.replace(tmp)
            print("Completed two-shot", i, flush=True)
    demos.read(tmp)
    tmp.replace(DEMO)


def run(assets):
    from direct.run import atomic_npz

    stamp = fingerprint()
    start = time.monotonic()
    m = scale.start(assets, "cuda")
    pace.throttle(m)
    voter = Voter(m)
    magnitude = float(m.weight.double().norm())
    limit = 0.02 * magnitude / np.linalg.norm(voter.axis)
    x, q = predict.bank(scale, m)
    y = {i: np.asarray(row) for i, row in enumerate(tasks.load("practice")) if i in plan.STUDY}
    print(scale.MODEL, "input digest", stamp, flush=True)
    for k, spec in enumerate([None, *plan.runs()]):
        dest = predict.path("large", k)
        if dest.exists():
            if seal.load("large", k)["stamp"].item() != stamp:
                raise ValueError("Stale supplemental run")
            continue
        if k == 0:
            data = dict(
                controls=predict.static(x, y, q, demos.read(DEMO), limit),
                norm=magnitude,
                device="cuda",
            )
        else:
            data = predict.episode(*spec, x, y, q, limit, 0.01 * magnitude, voter, trace=(k == 1))
        atomic_npz(dest, **data, stamp=stamp, index=k)
        m.restored()
        print(
            "large completed",
            k,
            round(time.monotonic() - start, 2),
            voter.features.cache_info(),
            flush=True,
        )
    print("Peak GPU MB", round(m.torch.cuda.max_memory_allocated() / 1e6, 2))


def commitment():
    stamp = fingerprint()
    baseline = seal.load("large", 0)
    if baseline["stamp"].item() != stamp:
        raise ValueError("Stale scale input")
    controls = baseline["controls"]
    if (
        controls.dtype != np.uint8
        or controls.max() > 1
        or controls.shape != (2, len(plan.STATIC), 55, 48)
    ):
        raise ValueError("Bad scale baseline")
    hashes = [seal.digest(baseline)]
    for k, (_, _, j, panel, order) in enumerate(plan.runs(), 1):
        data = seal.load("large", k)
        if data["stamp"].item() != stamp:
            raise ValueError("Stale trajectory")
        seal.verify(data, controls[j, 0], panel, order)
        hashes.append(seal.digest(data))
    return dict(
        protocol=registration.check(),
        supplement=check(),
        experiments={"large": dict(source=stamp, hashes=hashes)},
    )


def assess(path, folder):
    from . import grade

    record = commitment()
    if json.loads(path.read_bytes()) != record:
        raise ValueError("Changed supplement predictions")
    scores, logs = grade.assess(
        "large",
        grade.answers(),
        capture.sha(path),
        registration.check(),
        record["experiments"]["large"],
    )
    grade.write(folder, "large-counts.json", scores)
    grade.write(folder, "large-probes.json", logs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("register", "demo", "predict", "seal", "verify", "grade"))
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--commitment", type=Path, default=SEAL)
    p.add_argument("--out", type=Path, default=plan.OUTPUT)
    a = p.parse_args()
    if a.stage == "register":
        with LOCK.open("xb") as f:
            f.write(record())
        print(check())
    elif a.stage == "demo":
        demonstrations(a.assets)
    elif a.stage == "predict":
        run(a.assets)
    elif a.stage == "seal":
        data = tasks.serialize(commitment())
        with a.commitment.open("xb") as f:
            f.write(data)
        print(capture.sha(a.commitment))
    elif a.stage == "verify":
        if a.commitment.read_bytes() != tasks.serialize(commitment()):
            raise ValueError("Unmatched predictions")
        print("Matched scale predictions")
    else:
        assess(a.commitment, a.out)


if __name__ == "__main__":
    main()
