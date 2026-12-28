"""Last-layer sufficient statistics for reversible edits. Does not read any answers."""

from __future__ import annotations
from hashlib import sha256
import argparse
from pathlib import Path
import time
import json

import numpy as np

from . import tasks
from .fetch import ROOT

FEATURES = ROOT / "features"


def prompt(unit, row, flip):
    a, b = unit["options"][:: (-1 if flip else 1)]
    return (
        "Classify the input by following the task definition. "
        "Return only the letter A or B for the matching answer option.\n"
        "Definition: " + unit["instruction"] + "\n"
        "A. " + a + "\nB. " + b + "\nInput: " + unit["text"][row] + "\n"
        "Output the letter only."
    )


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def name(i):
    return FEATURES / f"{i:03d}.npz"


def identifier(i):
    return sha256(tasks.serialize([sha(tasks.MANIFEST), i, sha(Path(__file__))])).hexdigest()


def read(i):
    with np.load(name(i), allow_pickle=False) as f:
        if f["source"].item() != identifier(i):
            raise ValueError("Changed capture inputs")
        return {k: f[k] for k in f.files}


def capture(m, unit, batch):
    from hive.online_data import FeatureReader

    per = sum(tasks.SIZE)
    text = [prompt(unit, i, flip) for flip in (0, 1) for i in range(per)]
    lens = np.asarray([len(t) for t in m.tokenizer(text, add_special_tokens=False)["input_ids"]])
    order = np.argsort(lens, kind="stable")
    z = np.empty((len(text), m.weight.shape[1]), np.float32)
    r = np.empty((len(text), m.weight.shape[0]), np.float32)
    with FeatureReader(m.core) as reader:
        for start in range(0, len(order), batch):
            idx = order[start : start + batch]
            encoded = m.encode([text[i] for i in idx])
            if encoded.input_ids.shape[1] > 2048:
                raise ValueError("Oversized prompt")
            f = reader(encoded)
            z[idx], r[idx] = f.z, f.residual
    if not (np.isfinite(z).all() and np.isfinite(r).all()):
        raise ArithmeticError("Invalid captured state")
    return dict(z=z.reshape(2, per, -1), r=r.reshape(2, per, -1), eps=m.eps, d=m.d, batch=batch)


def start(assets, device):
    import torch
    from direct.run import Machine

    torch.manual_seed(91071)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    return Machine(assets, device, lambda: None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("partition", choices=["pilot", "study"])
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    from direct.run import atomic_npz

    units = tasks.load("inputs")
    if len(units) != 60 or args.batch < 1:
        raise ValueError("Unexpected schedule")
    requested = range(tasks.DEV) if args.partition == "pilot" else range(tasks.DEV, len(units))
    if args.partition == "study":
        # Fix cohort and transformation before loading real prompts.
        frozen = json.loads(Path("results/prospect/cohort.json").read_bytes())
        if frozen["files"] != {k: sha(Path(k)) for k in frozen["files"]}:
            raise ValueError("Cohort code has changed")
    m = start(args.assets, args.device)
    begin = time.perf_counter()
    with m.torch.inference_mode():
        for i in requested:
            if name(i).exists():
                a = read(i)
                if int(a["batch"]) != args.batch or a["device"].item() != args.device:
                    raise ValueError("Different collection configuration")
                continue
            out = capture(m, units[i], args.batch)
            atomic_npz(name(i), **out, source=identifier(i), device=args.device)
            print("Captured", i, "seconds", round(time.perf_counter() - begin, 1), flush=True)
    m.restored()
    if args.device == "cuda":
        print("Peak GPU MB", round(m.torch.cuda.max_memory_allocated() / 1e6))


if __name__ == "__main__":
    main()
