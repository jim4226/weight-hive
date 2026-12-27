"""Encode original-language transcripts in the offline study, never audio."""

import argparse
import time
from pathlib import Path

from direct.run import Machine, atomic_npz
from hive.intent_data import REVISION, digest
from scope.capture import encode, load, recipe
from scope.data import fingerprint
from scope.study import write_new

from . import minds


def capture(args):
    import torch

    if not 0 <= args.pause <= 120:
        raise ValueError("Invalid pause")
    _, _, data = minds.load(args.root)
    args.cache.mkdir(exist_ok=True, parents=True)
    names = ("fit", "tune")
    if args.lock is not None:
        from .speech_study import validate

        validate(args.lock, args.cache)
        names = ("hold",)
    machine = None
    for p in names:
        items = data[p]
        file = args.cache / (p + ".npz")
        info = file.with_suffix(".json")
        if not file.exists() and not info.exists():
            print("Encoding", p, len(items), flush=True)
            if machine is None:
                machine = Machine(args.assets, args.device, lambda: time.sleep(args.pause))
            with torch.inference_mode():
                r, z = encode(machine, [row.text for row in items])
            atomic_npz(file, r=r, z=z)
            write_new(
                info,
                {
                    "recipe": recipe(),
                    "sha256": digest(file),
                    "checkpoint": REVISION,
                    "device": args.device,
                    "torch": str(torch.__version__),
                    "data": fingerprint(items),
                },
            )
        load(args.cache, p, items)
        print("Verified", p, len(items), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/speech"))
    cli.add_argument("--root", type=Path, default=Path("cache/minds"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--pause", type=float, default=0)
    cli.add_argument("--hold-with-lock", dest="lock", type=Path)
    capture(cli.parse_args())
