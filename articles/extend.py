"""Fit inputs for online routing. Also try the tools when no earlier text has been lost."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import numpy as np

from direct.run import Machine, atomic_npz
from scope.study import write_new
from . import source, adapt, features, signal


def gather(records, k):
    return torch.cat([getattr(rec, k) for rec in records])


def collect(engine, vocab, span):
    small, long = features.capture(engine, span, vocab, paired=True)
    g, h = [features.gradients(f, vocab) for f in (small, long)]
    rows = []
    longer = {}

    def track(key, x):
        longer.setdefault(key, []).append(x.mean())

    for b in (2, 3):
        cases = signal.collect(small, b, vocab)
        updates = adapt.at(small, g, b, "center").proposals(small.inputs[:, b])
        r = small.residual[:, b]
        local, shared = adapt.own(updates) * 0.01, updates.sum(1) * 0.003
        local_loss, _ = adapt.measures(r + local, small.target[:, b], vocab)
        shared_loss, _ = adapt.measures(r + shared, small.target[:, b], vocab)
        rows.append(
            torch.column_stack(
                (
                    gather(cases, "signals"),
                    gather(cases, "loss"),
                    local_loss.flatten(),
                    shared_loss.flatten(),
                    gather(cases, "memory"),
                )
            )
        )
        engine.pace()
        saved = signal.collect(long, b, vocab)
        track("baseline", gather(saved, "loss"))
        for weight in (0.005, 0.01, 0.025, 0.05, 0.1):
            track("memory_" + str(weight), signal.mix(saved, weight)[0])
        shift = adapt.own(adapt.at(long, h, b, "center").proposals(long.inputs[:, b]))
        for size in (0.001, 0.003, 0.01, 0.03):
            val, _ = adapt.measures(long.residual[:, b] + size * shift, long.target[:, b], vocab)
            track("update_" + str(size), val)
        engine.pace()
    return torch.cat(rows).cpu().numpy(), {
        k: float(torch.stack(v).mean()) for k, v in longer.items()
    }


def make(a):
    fit = a.dest / "routers.npz"
    secondary = a.dest / "retained.json"
    if fit.exists() or secondary.exists() or not 0 <= a.pause <= 60:
        raise ValueError("Choose a fresh path and finite pause")
    engine = Machine(a.assets, a.device, lambda: time.sleep(a.pause))
    vocab = features.Vocabulary(engine)
    dev, _, available = source.select(engine.tokenizer)
    rows = []
    checks = []
    with torch.inference_mode():
        for start in range(0, len(dev), 4):
            x, check = collect(engine, vocab, dev[start : start + 4])
            rows.append(x)
            checks.append(check)
            print(len(rows), "of", len(dev) // 4, "calibration groups", flush=True)
        engine.restored()
    x = np.vstack(rows)
    if x.shape != (12288, len(signal.COLUMNS) + 4) or not np.isfinite(x).all():
        raise ArithmeticError("Calibration rows changed")
    if x[:, -1].min() < 0 or x[:, -1].max() > 1:
        raise ValueError("Invalid probability for observed token")
    atomic_npz(
        fit,
        x=x[:, :-4],
        short=x[:, -4],
        call=x[:, -3],
        write=x[:, -2],
        cache=x[:, -1],
        groups=np.repeat(np.arange(len(rows)), len(rows[0])),
    )
    metrics = {k: float(np.mean([d[k] for d in checks])) for k in checks[0]}
    print(available, "eligible articles", metrics, flush=True)
    write_new(secondary, dict(eligible=available, rows=len(x), scores=metrics))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--pause", type=float, default=0.0)
    cli.add_argument("--dest", type=Path, default=Path("cache/articles"))
    make(cli.parse_args())
