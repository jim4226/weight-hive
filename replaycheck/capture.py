"""Extract the last-layer inputs and unedited residuals, without labels."""

import argparse
from pathlib import Path
import time

import numpy as np

from direct.run import atomic_npz
from hive.online_data import FeatureReader
from prospect import capture, pace
from .calibrate import registry
from .design import MODELS, ROOT, FAMILIES, digest, hashcode
from .sources import META, source

BATCH = 12


def render(unit, i, j):
    row = unit["rows"][i]
    return capture.prompt(dict(instruction=unit["instruction"], options=row["options"],
                               text=[row["text"]]), 0, j)


def encode(machine, unit, batch=BATCH):
    # Same sorting and batch construction as prospect.capture.capture.
    prompts = [render(unit, i, j) for j in (0, 1) for i in range(96)]
    lengths = machine.tokenizer(prompts, add_special_tokens=False)["input_ids"]
    order = np.argsort(list(map(len, lengths)), kind="stable")
    z = np.empty((192, machine.weight.shape[1]), np.float32)
    r = np.empty((192, machine.weight.shape[0]), np.float32)
    with FeatureReader(machine.core) as reader:
        for start in range(0, len(order), batch):
            idx = order[start:start + batch]
            args = machine.encode([prompts[i] for i in idx])
            if args.input_ids.shape[1] > 2048:
                raise ValueError("Oversized input")
            features = reader(args)
            z[idx], r[idx] = features.z, features.residual
    if not np.isfinite(z).all() or not np.isfinite(r).all():
        raise ValueError("Invalid features")
    return dict(z=z.reshape(2, 96, -1), r=r.reshape(2, 96, -1),
                eps=machine.eps, d=machine.d)


def where(model, i):
    key = hashcode("capture", digest(META), digest(__file__), model, BATCH, i)
    return ROOT / model / f"input-{i:02d}.npz", key


def read(model, i, machine):
    path, key = where(model, i)
    with np.load(path, allow_pickle=False) as f:
        result = {k: f[k] for k in f.files}
    if (str(result["recipe"]) != key or result["eps"] != machine.eps or
            not np.array_equal(result["d"], machine.d)):
        raise ValueError("Feature stamp failed")
    return result


def load_machine(model, assets):
    m = registry(model).start(assets, "cuda")
    pace.throttle(m)
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    args = parser.parse_args()
    m = load_machine(args.model, args.assets)
    start = time.monotonic()
    inputs = source("inputs")
    if len(inputs) != FAMILIES:
        raise ValueError("Task count changed")
    with m.torch.inference_mode():
        for i, unit in enumerate(inputs):
            path, key = where(args.model, i)
            if not path.exists():
                out = encode(m, unit)
                m.restored()
                atomic_npz(path, **out, recipe=key)
            read(args.model, i, m)
            print(args.model, i + 1, "of", FAMILIES, "elapsed", round(time.monotonic() - start, 1),
                  flush=True)
    m.restored()
    print("Peak GPU MB", round(m.torch.cuda.max_memory_allocated() / 1e6))


if __name__ == "__main__":
    main()
