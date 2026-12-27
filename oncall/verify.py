"""Compare every byte of the full and compact rank-one changes on local caches."""

import argparse
import json
from pathlib import Path

import numpy as np

from direct.core import Basis, N
from direct.run import paths
from hive.fastweights import Features
from hive.intent_data import digest
from routing.collect import edit_file, require_frozen
from .compact import Packed


def check(records):
    axis = None
    count = edits = total = private = 0
    for data, c in records:
        x = Features(data["z"][:N], data["residual"][:N])
        basis = Basis.build(data["d"], x, float(data["eps"]))
        frozen = Packed.pack(basis, c, axis)
        axis = frozen.axis

        def byte_view(value):
            if value.dtype != np.float32 or not value.flags.c_contiguous:
                raise ValueError("Expected contiguous float32")
            return value.view(np.uint8)

        if not np.array_equal(byte_view(basis.matrix(c)), byte_view(frozen.matrix(c))):
            raise ValueError("Compact edit is different")
        count += 1
        edits += int(np.any(c))
        total += basis.directions.nbytes
        private += frozen.private_bytes
    if not count:
        raise ValueError("No changes tested")
    return dict(
        tools=count,
        nonzero=edits,
        direction_bytes_before=total,
        private_bytes_after=private,
        shared_bytes=axis.nbytes,
    )


def archive(routing, direct, cache):
    require_frozen(routing, direct)
    if cache is None:
        refs = json.loads((direct / "frozen.json").read_bytes())
        for j, h in enumerate(refs):
            p = paths(direct, j)[0]
            if digest(p) != h:
                raise ValueError("Reference file changed")
            with (
                np.load(p, allow_pickle=False) as data,
                np.load(edit_file(routing, j), allow_pickle=False) as e,
            ):
                yield data, e["writer"]
    else:
        for j, h in enumerate(json.loads((cache / "checked.json").read_bytes())):
            p = cache / f"{j:02}.npz"
            if digest(p) != h:
                raise ValueError("Tool file changed")
            with np.load(p, allow_pickle=False) as data:
                yield data, data["writer"]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--direct", type=Path, default=Path("cache/direct"))
    cli.add_argument("--routing", type=Path, default=Path("cache/routing"))
    cli.add_argument(
        "--oncall",
        type=Path,
        help="Use tools created during the stream instead of the 38 original pairs",
    )
    a = cli.parse_args()
    print(json.dumps(check(archive(a.routing, a.direct, a.oncall)), indent=2))
