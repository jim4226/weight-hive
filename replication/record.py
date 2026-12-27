"""Encode only scheduled rows with the existing Qwen encoder and prompts."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np

from hive.fastweights import Decoder, Features
from hive.intent_data import REVISION, digest, normalized
from hive.online import Parent
from hive.online_data import FeatureReader
from .data import FILE_SHA, tasks


def provenance():
    """Reject a resumed or scored menu after a prompt, split or model-code change."""
    repo = Path(__file__).resolve().parents[1]
    files = [
        "hive/intent_data.py",
        "hive/extract.py",
        "hive/synthesize.py",
        "hive/online.py",
        "hive/online_data.py",
        "hive/fastweights.py",
        "replication/data.py",
        "replication/record.py",
    ]
    return {
        s: hashlib.sha256((repo / s).read_text(encoding="utf8").encode("utf8")).hexdigest()
        for s in files
    }


def verify_source(info):
    gen = info.get("generator", {})
    if info.get("encoding_sources") != provenance():
        raise ValueError("Encoder code or prompt changed. Rebuild in an empty cache.")
    if (gen.get("seed"), gen.get("count")) != (407, 120):
        raise ValueError("Unexpected example generation settings")


def record(root: Path, cache: Path, device="cpu", pace=None, batch=24):
    import torch
    from hive.extract import encode, load
    from hive.synthesize import make_examples

    versions = {key: version(key) for key in ("numpy", "transformers", "tokenizers", "torch")}
    if batch < 1:
        raise ValueError("Positive batch required")
    menus = tasks(root, download=True)
    dev = torch.device(device)
    torch.set_float32_matmul_precision("highest")
    model, tokenizer, ids = load(root, dev)
    core = model.model
    cache.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode():
        gamma = core.norm.weight.cpu().numpy()
        basis = model.lm_head.weight[ids].cpu().numpy() * gamma
        decoder = Decoder(basis, core.norm.variance_epsilon)

        for j, task in enumerate(menus, 1):
            name = cache / f"menu-{j}"
            if name.with_suffix(".json").exists():
                _, info = read(name, task)
                if (
                    info["device"] != device
                    or info["batch"] != batch
                    or info.get("packages") != versions
                ):
                    raise ValueError("Different run parameters in cache")
                continue
            synthetic, meta = make_examples(model, tokenizer, dev, task.labels, pace=pace)
            known = {normalized(x) for x in synthetic}
            info = dict(
                menu=j,
                labels=task.labels,
                source=FILE_SHA,
                model=REVISION,
                torch=str(torch.__version__),
                device=device,
                batch=batch,
                generator=meta,
                packages=versions,
                encoding_sources=provenance(),
                passes=[],
            )
            with FeatureReader(core) as reader:

                def capture(tag, questions):
                    begin = time.monotonic()
                    chunks = []
                    tokens = 0
                    for i in range(0, len(questions), batch):
                        if pace is not None:
                            pace()
                        x = encode(tokenizer, questions[i : i + batch], 0, dev, intents=task.labels)
                        tokens += int(x.attention_mask.sum())
                        chunks.append(reader(x).residual)
                    # Parent.embed reads only the residual, not the pre-MLP feature.
                    result = Features(
                        np.empty((len(questions), 0), dtype=np.float32), np.vstack(chunks)
                    )
                    info["passes"].append(
                        dict(
                            tag=tag,
                            rows=len(questions),
                            tokens=tokens,
                            seconds=round(time.monotonic() - begin, 4),
                        )
                    )
                    print(j, info["passes"][-1], flush=True)
                    return result

                parent = Parent.create(
                    decoder,
                    gamma,
                    capture("anchors", [x.replace("_", " ") for x in task.labels] + synthetic),
                )
                train = parent.embed(capture("train", [task.train[i].text for i in task.used]))
                test = parent.embed(capture("test", [item.text for item in task.test]))
            np.savez(
                name.with_suffix(".npz"),
                initial=parent.prototypes,
                ids=task.used,
                train=train,
                test=test,
                overlaps=[normalized(item.text) in known for item in task.test],
            )
            info["digest"] = digest(name.with_suffix(".npz"))
            if dev.type == "cuda":
                info["peak_mib"] = round(torch.cuda.max_memory_allocated(dev) / 2**20, 2)
            name.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


def read(name, task):
    info = json.loads(name.with_suffix(".json").read_bytes())
    verify_source(info)
    if (
        tuple(info["labels"]) != task.labels
        or info["model"] != REVISION
        or info["source"] != FILE_SHA
        or digest(name.with_suffix(".npz")) != info["digest"]
    ):
        raise ValueError("Different cache or data")
    with np.load(name.with_suffix(".npz"), allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    if (
        not np.array_equal(arrays["ids"], task.used)
        or arrays["overlaps"].shape != (len(task.test),)
        or arrays["overlaps"].dtype != bool
    ):
        raise ValueError("Different draws or overlap flags")
    for key, n in [("initial", 20), ("train", len(task.used)), ("test", len(task.test))]:
        values = arrays[key]
        if (
            values.shape != (n, 896)
            or values.dtype != np.float32
            or not np.isfinite(values).all()
            or not np.allclose(np.linalg.norm(values, axis=1), 1.0, atol=1e-5)
        ):
            raise ValueError("Invalid embedding array")
    return arrays, info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/massive"))
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    cli.add_argument("--pause", type=float, default=0.0)
    args = cli.parse_args()
    if args.pause < 0:
        cli.error("Need a nonnegative pause")
    record(args.assets, args.cache, args.device, pace=lambda: time.sleep(args.pause))
