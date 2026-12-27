"""Eight-key in-context comparison. No edits or gate, identical A/B options."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from .core import N, JOBS, load_rows, paired, pairs, prepare, test_examples, train_examples
from .run import Machine, atomic_npz, configuration, user_prompt, write_new
from .score import csv_write
from hive.intent_data import digest


def example_prompt(text, names, keys):
    prefix, suffix = user_prompt(text, names).split("Message: ", 1)
    if len(keys) != N:
        raise ValueError("Include exactly the eight keys")
    examples = "\n".join("Message: " + q + "\nAnswer: " + "AB"[y] for _, q, y in keys)
    return prefix + examples + "\nMessage: " + suffix


def context_call(machine, texts, names, keys):
    machine.pace()
    batch = machine.encode([example_prompt(q, names, keys) for q in texts])
    base_tokens = machine.encode([user_prompt(q, names) for q in texts]).attention_mask.sum(axis=1)
    hidden = machine.core(**batch, use_cache=False).last_hidden_state[:, -1, :]
    logits = hidden @ machine.outputs.T
    scores = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Unusable A/B margin")
    return (
        (scores > 0).astype(int),
        batch.attention_mask.sum(axis=1).cpu().numpy(),
        base_tokens.cpu().numpy(),
    )


def collect(root, cache, device, pace=lambda: None):
    import torch

    prepare(root)
    train, test = load_rows(root, "train"), load_rows(root, "test")
    metadata = configuration(device)
    metadata["context_code"] = digest(Path(__file__))
    header = cache / "environment.json"
    cache.mkdir(parents=True, exist_ok=True)
    if not header.exists():
        if any(cache.iterdir()):
            raise FileExistsError("Use an empty context cache")
        write_new(header, metadata)
    if json.loads(header.read_bytes()) != metadata:
        raise ValueError("Context cache source or environment changed")
    machine = Machine(root, device, pace)
    with torch.inference_mode():
        for j, names in enumerate(pairs(train)):
            dest = cache / f"{j:02}.npz"
            if dest.exists():
                continue
            keys = train_examples(train, names, j)[:N]
            queries = [x[1] for x in test_examples(test, names)]
            parts = [
                context_call(machine, queries[k : k + 16], names, keys)
                for k in range(0, len(queries), 16)
            ]
            pred, tokens, short = [np.concatenate(p) for p in zip(*parts)]
            atomic_npz(dest, pred=pred, tokens=tokens, short=short)
            print(f"Encoded 8-shot prompt {j + 1}/{JOBS}", flush=True)
    record = [digest(cache / f"{j:02}.npz") for j in range(JOBS)]
    if not (cache / "frozen.json").exists():
        write_new(cache / "frozen.json", record)
    if json.loads((cache / "frozen.json").read_bytes()) != record:
        raise ValueError("Context cache changed")


def compare(root, cache, binary, out):
    if out.exists():
        raise FileExistsError("Choose a new context result folder")
    record = [digest(cache / f"{j:02}.npz") for j in range(JOBS)]
    if json.loads((cache / "frozen.json").read_bytes()) != record:
        raise ValueError("Context cache does not match freeze")
    test = load_rows(root, "test")
    with (binary / "predictions.csv").open(encoding="utf8", newline="") as src:
        evaluated = list(csv.DictReader(src))
    if len(evaluated) != JOBS * 80:
        raise ValueError("Incomplete direct predictions")
    rows, metrics = [], []
    for j, names in enumerate(pairs(load_rows(root, "train"))):
        queries = test_examples(test, names)
        with np.load(cache / f"{j:02}.npz", allow_pickle=False) as a:
            if any(a[k].shape != (80,) for k in ("pred", "short", "tokens")):
                raise ValueError("Wrong number of inputs")
            for i, (idx, _, y) in enumerate(queries):
                prev = evaluated[j * 80 + i]
                if (int(prev["task"]), int(prev["row"]), int(prev["target"])) != (j, idx, y):
                    raise ValueError("Reordered test set")
                rows.append(
                    dict(
                        task=j,
                        row=idx,
                        target=y,
                        base=int(prev["base"]),
                        writer=int(prev["writer"]),
                        context=int(a["pred"][i]),
                        tokens=int(a["tokens"][i]),
                        short=int(a["short"][i]),
                    )
                )
        metrics.append(
            {
                p: np.mean([row[p] == row["target"] for row in rows[-80:]])
                for p in ("base", "writer", "context")
            }
        )
    values = {p: np.array([r[p] for r in metrics]) for p in metrics[0]}
    summary = dict(
        accuracy={p: float(v.mean()) for p, v in values.items()},
        context_minus_base=paired(values["context"], values["base"]),
        writer_minus_context=paired(values["writer"], values["context"]),
        totals={k: sum(r[k] for r in rows) for k in ["tokens", "short"]},
        environment=json.loads((cache / "environment.json").read_bytes()),
    )
    out.mkdir(parents=True, exist_ok=False)
    csv_write(out / "predictions.csv", rows)
    write_new(out / "summary.json", summary)
    print(summary["accuracy"], summary["totals"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--cache", type=Path, default=Path("cache/context"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--pause", type=float, default=0.0)
    p.add_argument("--binary", type=Path, required=True, help="Completed direct.score archive")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.pause < 0 or args.out.exists() or not (args.binary / "predictions.csv").is_file():
        p.error("Need a direct archive, a new output path and a nonnegative pause.")
    collect(args.assets, args.cache, args.device, lambda: time.sleep(args.pause))
    compare(args.assets, args.cache, args.binary, args.out)
