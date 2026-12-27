"""One pass over the second menu's fresh validation requests. No test-time fitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .fastweights import Features
from .intent_data import REVISION, digest, examples
from .online_data import FeatureReader, LABELS


def read(folder):
    meta = json.loads((folder/"run.json").read_bytes())
    f = folder/"validation.npz"
    if (meta["model_revision"] != REVISION or meta["labels"] != list(LABELS)
            or meta["sha256"] != digest(f)):
        raise ValueError("unexpected validation cache")
    with np.load(f, allow_pickle=False) as a:
        return Features(a["z"],a["residual"]), meta


def encode_holdout(root, folder, device):
    from .extract import encode, load, synchronize
    import torch

    dev = torch.device(device)
    folder.mkdir(exist_ok=False, parents=True)
    model, tok, _ = load(root, dev)
    requests = examples(root, "val", LABELS)[0]
    zs, rs = [], []
    tokens = 0
    synchronize(dev)
    start = perf_counter()
    with torch.inference_mode(), FeatureReader(model.model) as reader:
        for i in range(0,len(requests),16):
            x = encode(tok, requests[i:i+16], 0, dev, LABELS)
            out = reader(x)
            zs.append(out.z)
            rs.append(out.residual)
            tokens += int(x.attention_mask.sum())
    synchronize(dev)
    secs = round(perf_counter()-start,4)
    path = folder/"validation.npz"
    np.savez(path, z=np.concatenate(zs), residual=np.concatenate(rs))
    meta = dict(model_revision=REVISION, labels=LABELS, device=device, rows=len(requests),
                tokens=tokens, seconds=secs, sha256=digest(path))
    (folder/"run.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
    print(len(requests), "fresh requests", tokens, "tokens", secs, "seconds")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--holdout", type=Path, default=Path("cache/holdout"))
    cli.add_argument("--device", default="cpu", choices=["cpu","cuda"])
    args = cli.parse_args()
    encode_holdout(args.assets, args.holdout, args.device)
