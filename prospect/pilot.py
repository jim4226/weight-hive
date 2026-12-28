"""Small rehearsal. This command never opens study captures or final answers."""

import argparse
from pathlib import Path
import numpy as np

from . import capture, tasks, plan
from .decide import Voter
from .edit import convert
from .stream import play


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=plan.MODELS)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    engine = capture
    if args.model == "smol":
        from . import second as engine
    model = engine.start(args.assets, args.device)
    from .pace import throttle

    throttle(model)
    voter = Voter(model)
    size = float(model.weight.double().norm())
    limit = 0.02 * size / np.linalg.norm(voter.axis)
    print("projection norm", size, "max right norm", limit)
    for n in (12, 16, 18):
        for delta in (1, 4):
            for k in range(3):
                offers = [n + delta * (i == k) for i in range(3)]
                print("votes", offers, voter.choose(np.zeros(model.weight.shape[1]), offers))
    keys = tuple(range(tasks.DEV))
    practice = tasks.load("practice")[: tasks.DEV]
    x = {k: convert(engine.read(k)).part(slice(0, 48)) for k in keys}
    y = {k: np.array(practice[k]) for k in keys}
    replay = [plan.replay(0, 0, keys, t) for t in keys]
    for j in (0, 1):
        for tag in plan.TRAJECTORIES:
            from .teacher import Student

            judge = Student(voter, 0.01 * size) if tag == "student" else voter
            h = play(tag, x, None if tag == "blind" else y, keys, replay, j, limit, judge, 0, 0)
            print(
                j,
                tag,
                [(z.suggestion, z.action) for z in h.records],
                "max fraction of cap",
                round(max(np.linalg.norm(z.candidate) / limit for z in h.records), 3),
            )
    model.restored()


if __name__ == "__main__":
    main()
