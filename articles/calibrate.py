"""Explore update size and memory on 64 development articles only."""

import argparse
from collections import defaultdict
from pathlib import Path
import time

import torch

from direct.run import Machine
from scope.study import write_new
from .features import Vocabulary, capture, gradients
from . import adapt as alg, source

STRENGTH = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
BETA = (0.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)
MASS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.20, 0.35)
KINDS = ("unit", "center", "raw")


def group(engine, vocab, articles):
    feat = capture(engine, articles, vocab)
    g = gradients(feat, vocab)
    scores = defaultdict(list)
    for b in (2, 3):
        r, y = feat.residual[:, b], feat.target[:, b]
        for tag, s in (("leave", r), ("retain", feat.retained[:, b])):
            loss, top = alg.measures(s, y, vocab)
            scores[tag].append(loss.mean())
            scores[tag + "-hits"].append((top == y).double().mean())
            if tag == "leave":
                original = loss
        history = alg.history(feat.residual, b)
        tokens = alg.history(feat.target, b)
        table = {}
        for beta in BETA:
            target = alg.cache_mass(r, y, history, tokens, beta)
            table[beta] = target
            for weight in MASS:
                mixture = (1 - weight) * torch.exp(-original) + weight * target
                scores[f"cache_{beta}_{weight}"].append(-mixture.log().mean())
        for kind in KINDS:
            offer = alg.at(feat, g, b, kind)
            delta = offer.proposals(feat.inputs[:, b])
            for dest, move in (("local", alg.own(delta)), ("shared", delta.sum(1))):
                for strength in STRENGTH:
                    values, _ = alg.measures(r + strength * move, y, vocab)
                    scores[f"{dest}_{kind}_{strength}"].append(values.mean())
                    if dest == "local":
                        for beta in (8.0, 16.0, 32.0):
                            for w in (0.01, 0.05, 0.10):
                                mixture = (1 - w) * torch.exp(-values) + w * table[beta]
                                scores[f"mix_{kind}_{strength}_{beta}_{w}"].append(
                                    -mixture.log().mean()
                                )
                engine.pace()
    return {k: float(torch.stack(v).mean()) for k, v in scores.items()}


def main(a):
    if a.out.exists() or not 1 <= a.groups <= 16 or not 0 <= a.pause <= 60:
        raise ValueError("Choose a fresh path and a valid group count and pause")
    source.prepare()
    engine = Machine(a.assets, a.device, lambda: time.sleep(a.pause))
    vocabulary = Vocabulary(engine)
    dev, _, available = source.select(engine.tokenizer)
    print("Calibration", len(dev), "eligible", available, flush=True)
    rows = []
    begin = time.perf_counter()
    with torch.inference_mode():
        for i in range(a.groups):
            stats = group(engine, vocabulary, dev[4 * i : 4 * i + 4])
            rows.append(stats)
            means = {k: sum(v[k] for v in rows) / len(rows) for k in rows[0]}
            opt = {}
            for prefix in ("local", "shared", "cache", "mix"):
                k = min((k for k in means if k.startswith(prefix + "_")), key=means.get)
                opt[k] = round(means[k] - means["leave"], 5)
            print(
                i + 1,
                "elapsed",
                round(time.perf_counter() - begin, 1),
                "long",
                round(means["retain"] - means["leave"], 5),
                opt,
                flush=True,
            )
    engine.restored()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(a.out, dict(eligible=available, groups=len(rows), means=means))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--pause", type=float, default=0)
    p.add_argument("--groups", type=int, default=16)
    p.add_argument("--out", type=Path, default=Path("cache/articles/dev.json"))
    main(p.parse_args())
