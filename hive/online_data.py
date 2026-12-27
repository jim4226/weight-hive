"""A new CLINC menu, one pass per real request, fixed label-name anchors."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .fastweights import Decoder, Features
from .intent_data import REVISION, digest, examples

LABELS = (
    "reminder", "reminder_update", "meeting_schedule", "schedule_meeting",
    "tire_change", "tire_pressure", "oil_change_how", "oil_change_when",
    "recipe", "ingredients_list", "ingredient_substitution", "cook_time",
    "distance", "directions", "current_location", "share_location",
    "change_speed", "change_accent", "change_volume", "change_language",
)
GROUPS = ("planning", "vehicle", "kitchen", "navigation")
FILES = ("train.npz", "test.npz", "anchors.npz", "decoder.npz", "generated.json")


def read_cache(cache: Path, labels=LABELS):
    info = json.loads((cache/"run.json").read_bytes())
    if tuple(info["labels"]) != tuple(labels) or info["model_revision"] != REVISION:
        raise ValueError("mismatched model or menu")
    for file in FILES:
        if digest(cache/file) != info["file_hashes"][file]:
            raise ValueError(f"changed cache file {file}")

    def cached(name):
        with np.load(cache/name, allow_pickle=False) as arrays:
            return Features(arrays["z"], arrays["residual"])

    with np.load(cache/"decoder.npz", allow_pickle=False) as arrays:
        decoder = Decoder(arrays["basis"], float(arrays["eps"]))
        gamma = arrays["gamma"]
    anchor, train, test = (cached(x) for x in ("anchors.npz", "train.npz", "test.npz"))
    for n, features in zip((140, 1600, 600), (anchor, train, test)):
        if (len(features.z) != n or len(features.residual) != n
                or not np.isfinite(features.z).all() or not np.isfinite(features.residual).all()):
            raise ValueError("invalid activations")
    generated = json.loads((cache/"generated.json").read_bytes())
    if len(generated) != 120:
        raise ValueError("wrong number of generations")
    return decoder, gamma, anchor, train, test, generated, info


def record(root: Path, cache: Path, device: str, batch: int, labels=LABELS, pace=None):
    from .extract import encode, load, synchronize
    from .synthesize import make_examples
    import torch
    import time

    if batch < 1:
        raise ValueError("positive batch required")
    cache.mkdir(parents=True, exist_ok=False)
    dev = torch.device(device)
    torch.set_float32_matmul_precision("highest")
    model, tok, ids = load(root, dev)
    core = model.model
    texts, meta = make_examples(model, tok, dev, labels, pace=pace)
    (cache/"generated.json").write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
    info = dict(labels=labels, model_revision=REVISION, device=device, batch=batch,
                generation=meta, passes=[], torch=str(torch.__version__), dtype="float32")
    with torch.inference_mode():
        gamma = core.norm.weight.cpu().numpy()
        basis = model.lm_head.weight[ids].cpu().numpy()*gamma
        np.savez(cache/"decoder.npz", gamma=gamma, basis=basis, eps=core.norm.variance_epsilon)
        queues = {"anchors": [k.replace("_", " ") for k in labels]+texts,
                  "train": examples(root, "train", labels)[0],
                  "test": examples(root, "test", labels)[0]}
        with FeatureReader(core) as capture:
            for split, queries in queues.items():
                zs, rs = [], []
                tokens = 0
                synchronize(dev)
                start = time.perf_counter()
                for i in range(0, len(queries), batch):
                    if pace is not None:
                        pace()
                    encoded = encode(tok, queries[i:i+batch], 0, dev, intents=labels)
                    tokens += int(encoded.attention_mask.sum())
                    f = capture(encoded)
                    zs.append(f.z)
                    rs.append(f.residual)
                synchronize(dev)
                row = dict(split=split, tokens=tokens, rows=len(queries),
                           seconds=round(time.perf_counter()-start, 4))
                info["passes"].append(row)
                print(row, flush=True)
                np.savez(cache/(split+".npz"), z=np.concatenate(zs), residual=np.concatenate(rs))
        if dev.type == "cuda":
            info["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(dev)/2**20, 1)
    info["file_hashes"] = {f:digest(cache/f) for f in FILES}
    (cache/"run.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")


class FeatureReader:
    """Collect just the last-token features during the ordinary forward pass."""

    def __init__(self, core):
        self.core = core
        self.handles = []
        self.parts = {}

    def __enter__(self):
        def record(key):
            def save(module, args):
                self.parts[key] = args[0][:, -1, :].detach().float().cpu().numpy().copy()
            return save
        self.handles = [
            self.core.layers[-1].mlp.down_proj.register_forward_pre_hook(record("z")),
            self.core.norm.register_forward_pre_hook(record("residual")),
        ]
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.parts.clear()

    def __call__(self, encoded):
        self.parts.clear()
        self.core(**encoded, use_cache=False)
        return Features(**self.parts)


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/online"))
    cli.add_argument("--device", default="cpu", choices=["cuda","cpu"])
    cli.add_argument("--batch", type=int, default=24)
    args = cli.parse_args()
    record(args.assets, args.cache, args.device, args.batch)
