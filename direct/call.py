"""Call a frozen two-label tool by ID. Print labels only. No external actions."""

import argparse
import json
from pathlib import Path

import numpy as np

from .core import Basis, JOBS, N, load_rows, pairs
from .run import Machine, paths
from hive.fastweights import Features
from hive.intent_data import digest


def read_tool(cache, index):
    if not 0 <= index < JOBS:
        raise ValueError("Unknown tool")
    path = paths(cache, index)[0]
    if digest(path) != json.loads((cache / "frozen.json").read_bytes())[index]:
        raise ValueError("Tool does not match its frozen record")
    with np.load(path, allow_pickle=False) as src:
        basis = Basis.build(src["d"], Features(src["z"][:N], src["residual"][:N]), float(src["eps"]))
        return basis, src["accepted"].copy()


def call(machine, cache, index, names, text):
    if not isinstance(text, str) or not 0 < len(text.strip()) <= 800:
        raise ValueError("Supply one nonempty request of at most 800 characters")
    basis, c = read_tool(cache, index)
    if not np.allclose(machine.d, basis.d, rtol=1e-6, atol=1.0e-7):
        raise ValueError("The edit belongs to a different model")
    with machine.torch.inference_mode():
        before = float(machine.live(names, [text], basis, np.zeros(N))[0])
        after = float(machine.live(names, [text], basis, c)[0])
        machine.restored()
    if not np.all(np.isfinite([before, after])):
        raise ValueError("Nonfinite model result")
    return dict(
        tool=index,
        options=names,
        original=names[int(before > 0)],
        answer=names[int(after > 0)],
        edited_coordinates=int(np.count_nonzero(c)),
        restored=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--cache", type=Path, default=Path("cache/direct"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument(
        "--list", action="store_true", help="list pairs and whether a nonzero edit survived"
    )
    p.add_argument("--tool", type=int)
    p.add_argument("--text", help="short public example")
    a = p.parse_args()
    jobs = pairs(load_rows(a.assets, "train"))
    if a.list:
        for i, names in enumerate(jobs):
            _, c = read_tool(a.cache, i)
            print(f"{i:02}  {names[0]} / {names[1]}   ({int(np.count_nonzero(c))} edits)")
        return
    if a.tool is None or not 0 <= a.tool < JOBS or not a.text or a.list:
        p.error("Choose --list or supply --tool and --text")
    print(
        json.dumps(
            call(Machine(a.assets, a.device, lambda: None), a.cache, a.tool, jobs[a.tool], a.text)
        )
    )


if __name__ == "__main__":
    main()
