"""Choose and temporarily merge one specialist for an unlabelled example."""

import argparse
import json
from pathlib import Path

import numpy as np
from direct.core import JOBS, Basis, N, load_rows, pairs
from direct.run import Machine, paths
from hive.fastweights import Features
from .collect import embed, edit_file, require_frozen, router


def infer(machine, chooser, pairs, cache, direct, text):
    """Return diagnostic labels. This function never takes any real-world action."""
    if not 0 < len(text.strip()) <= 800:
        raise ValueError("Need one short, nonempty public example")
    with machine.torch.inference_mode():
        v = embed(machine, [text])
        caller = int(chooser.predict(v)[0])
        if not 0 <= caller < 2 * JOBS:
            raise ValueError("Unknown route")
        j = caller // 2
        with np.load(edit_file(cache, j), allow_pickle=False) as state:
            c, mu = state["writer"], float(state["mu"])
        path = paths(direct, j)[0]
        from hive.intent_data import digest

        if digest(path) != json.loads((direct / "frozen.json").read_bytes())[j]:
            raise ValueError("Support changed")
        with np.load(path, allow_pickle=False) as f:
            basis = Basis.build(f["d"], Features(f["z"][:N], f["residual"][:N]), float(f["eps"]))
        if not np.allclose(basis.d, machine.d, atol=1e-7, rtol=1e-6) or not np.isfinite(mu):
            raise ValueError("Different model or invalid offset")
        m = float(machine.live(pairs[j], [text], basis, c)[0])
        restored = machine.restored()
        if not np.isfinite(m):
            raise ValueError("Model output is not finite")
        return dict(
            caller=pairs[j][caller % 2],
            tool=j,
            options=pairs[j],
            specialist=pairs[j][int(m > mu)],
            edited_coordinates=int(np.count_nonzero(c)),
            threshold_applied=True,
            restored=restored,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--direct", type=Path, default=Path("cache/direct"))
    cli.add_argument("--cache", type=Path, default=Path("cache/routing"))
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    cli.add_argument("--text", required=True, help="Public example only, at most 800 characters")
    args = cli.parse_args()
    require_frozen(args.cache, args.direct)
    jobs = pairs(load_rows(args.assets, "train"))
    machine = Machine(args.assets, args.device, lambda: None)
    value = infer(machine, router(args.cache), jobs, args.cache, args.direct, args.text)
    print(json.dumps(value, indent=2))


if __name__ == "__main__":
    main()
