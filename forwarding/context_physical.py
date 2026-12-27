"""Physically insert the prespecified two-sided write and check 128 fresh prefixes."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from direct.run import Machine
from hive.intent_data import digest
from hive.live_check import merged
from scope.study import write_new
from . import context_samples as samples
from . import context_study as study
from . import context_metric as metric
from . import curvature, prose


def comparison(expected, live):
    return dict(
        disagreements=int((expected["top"] != live["tops"]).sum()),
        peak_loss_difference=float(np.max(np.abs(expected["loss"] - live["loss"]))),
        hits=live["hits"],
        mean_loss=float(live["loss"].mean()),
    )


def run(args):
    if not 0 <= args.pause <= 120 or args.output.exists():
        raise ValueError("Use a fresh file and finite pause")
    from pyarrow import parquet

    folder = args.cache
    state = study.restore(folder, args.lock)
    raw, target = study.corpus(folder, "test", digest(args.lock))
    n = study.N_LIVE
    cut = tuple(t[:n] for t in raw)
    old, new, _ = study.changes(state, cut, "prose")["both"]
    vocab, eps = curvature.language_head(args.assets)
    exact = metric.evaluate(cut[0], {"both": (old, new)}, vocab, eps, target[:n])
    del vocab
    engine = Machine(args.assets, args.device, lambda: time.sleep(args.pause))

    def encode(part, signature):
        file = args.source / (part + ".parquet")
        if digest(file) != signature:
            raise ValueError("Different source")
        rows = parquet.read_table(file, columns=["text"], use_threads=False)["text"].to_pylist()
        return [engine.tokenizer.encode(s, add_special_tokens=False) for s in rows if s.strip()]

    x, y, _ = samples.independent(
        encode("test", samples.TEST_SHA), encode("validation", prose.ARCHIVE_SHA)
    )
    ids = sorted(set(engine.tokenizer.get_vocab().values()))
    if not np.array_equal(np.asarray(ids)[target], y):
        raise ValueError("The targets changed")
    torch = engine.torch
    with torch.inference_mode():
        initial, memory = prose.measure(engine, x[:n], y[:n], ids)
        patch = torch.as_tensor(
            state["mixed"] @ state["new_right"].T, device=engine.dev, dtype=engine.weight.dtype
        )
        if not torch.isfinite(patch).all():
            raise ArithmeticError("Bad patch")
        with merged(engine.weight, patch):
            count = int(torch.count_nonzero(engine.weight - engine.original))
            measured, _ = prose.measure(engine, x[:n], y[:n], ids, memory)
        if engine.restored() is not True or count <= 0:
            raise ArithmeticError("No edit or original weights not restored")
    result = dict(
        lock=digest(args.lock),
        features=digest(folder / "test.npz"),
        rows=n,
        revision=study.REVISION,
        device=args.device,
        torch=str(torch.__version__),
        changed_weights=count,
        restored=True,
        original=comparison(exact["original"], initial),
        both=comparison(exact["both"], measured),
        top_changes=int((initial["tops"] != measured["tops"]).sum()),
        mean_kl=float(measured["kl"].mean()),
        peak_kl_difference=float(np.max(np.abs(measured["kl"] - exact["both"]["kl"]))),
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_new(args.output, result)
    print(
        "Restored",
        result["restored"],
        "Top discrepancies",
        result["original"]["disagreements"],
        result["both"]["disagreements"],
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("cache/prose"))
    parser.add_argument("--cache", type=Path, default=study.DEST)
    parser.add_argument("--assets", type=Path, default=Path("assets"))
    parser.add_argument("--lock", type=Path, default=study.LOCK)
    parser.add_argument("--output", type=Path, default=Path("runs/context/physical.json"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--pause", type=float, default=0)
    run(parser.parse_args())
