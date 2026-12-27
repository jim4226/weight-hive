"""Replay feedback in order. Select the diagnostics, freeze and then encode new requests."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from choice.collect import cached
from direct.core import unit
from direct.run import Machine, configuration
from hive.evaluate import csv_out
from hive.intent_data import digest
from oncall.collect import settings
from routing.collect import embed, router, require_frozen, save_or_check
from .split import LOCK, locked
from .policy import classify, features, frozen_parameters, replay, ridge, tune

STEP = 128


def targets(rows):
    return np.asarray([label for _, _, label in rows])


def make_table(rows, scores):
    return [
        dict(row=r, target=y, **{k: int(v[i]) for k, v in scores.items()})
        for i, (r, _, y) in enumerate(rows)
    ]


def result(a, b, y):
    ref = b == y
    yes = a == y
    return dict(
        correct=int(yes.sum()),
        fixed=int((yes & ~ref).sum()),
        broken=int((ref & ~yes).sum()),
        macro=float(np.mean([yes[y == k].mean() for k in np.unique(y)])),
    )


def summarize(train, truth, index, final, y):
    counts = {k: int((v == truth).sum()) for k, v in train.items()}
    scored = {k: result(v, final["frozen"], y) for k, v in final.items()}
    c = {k: v["correct"] for k, v in scored.items()}
    return dict(
        train=counts,
        selected=index,
        test=scored,
        passed=c["reject"] >= c["frozen"] + 21
        and c["reject"] > max(c[k] for k in ("confirm", "recent", "scalar")),
    )


def read_vectors(folder, name, label):
    file = folder / name
    if digest(file) != json.loads((folder / "route-lock.json").read_bytes())[label]:
        raise ValueError("Previous representation changed")
    with np.load(file, allow_pickle=False) as z:
        v = z["vectors"]
        old = z["caller"] if label == "digest" else z["decisions"][:, 0]
        if len(v) != len(old):
            raise ValueError("Bad representation rows")
        return v, old


def fit(chooser, train, dev, train_file, dev_file):
    v0, base = read_vectors(train_file, "first.npz", "first")
    v1, baseline = read_vectors(dev_file, "routing.npz", "digest")
    history = unit(v0 - chooser.center)
    x = unit(v1 - chooser.center)
    models, answers = replay(chooser.prototypes, history, targets(train))
    metrics, index = tune(models["reject"], x, targets(dev))
    if not np.array_equal(answers["frozen"], base) or not np.array_equal(metrics["mean_0"], baseline):
        raise ValueError("Frozen reference differs")
    weights = ridge(chooser.references, chooser.labels, len(chooser.prototypes))
    params = frozen_parameters(models, weights, index)
    return answers, metrics, index, params


def fingerprint(params):
    h = hashlib.sha256()
    for label, (w, b) in params.items():
        h.update(label.encode("ascii"))
        for v in (w, b):
            h.update(np.asarray(v, dtype="<f8").tobytes(order="C"))
    return h.hexdigest()


def seal(routing, oncall, device, params, index):
    code = hashlib.sha256()
    for name in ("split.py", "study.py", "policy.py"):
        code.update(Path(__file__).with_name(name).read_text(encoding="utf8").encode("utf8"))
    return dict(
        environment=settings(routing, device),
        code=code.hexdigest(),
        manifest=digest(LOCK),
        base=digest(routing / "support.npz"),
        adapt=digest(oncall / "first.npz"),
        development=digest(routing / "routing.npz"),
        parameters=fingerprint(params),
        selected=index,
    )


def collect(assets, folder, device, pace, items, read_only):
    machine = None
    expected = folder / "complete.json"
    parts = []
    checks = {}
    if read_only and not expected.exists():
        raise ValueError("Replay requires the complete cache")
    for i in range(0, len(items), STEP):

        def fresh(start=i):
            nonlocal machine
            if read_only:
                raise ValueError("Refuse to fit from a partial record")
            if machine is None:
                machine = Machine(assets, device, pace)
            with machine.torch.inference_mode():
                v = embed(machine, items[start : start + STEP])
            if not machine.restored():
                raise ValueError("Unexpected model modification")
            return dict(vectors=v)

        path = folder / f"query-{i:04}.npz"
        checks[path.name] = cached(path, fresh, expected.exists())
        with np.load(path, allow_pickle=False) as z:
            rows = z["vectors"]
            if len(rows) != len(items[i : i + STEP]):
                raise ValueError("Wrong vector count")
            parts.append(rows)
        if not read_only:
            print("Encoded through", min(i + STEP, len(items)), flush=True)
    save_or_check(expected, checks)
    return np.vstack(parts)


def run(root, direct, routing, oncall, cache, device, pace, output=None):
    if output is not None and output.exists():
        raise FileExistsError("Use a new score folder")
    require_frozen(routing, direct)
    data = locked(root)
    if json.loads((oncall / "environment.json").read_bytes()) != settings(
        routing, device
    ) or json.loads((direct / "environment.json").read_bytes()) != configuration(device):
        raise ValueError("Original environment required")
    chooser = router(routing)
    predictions, dev, index, params = fit(chooser, data["train"], data["dev"], oncall, routing)
    check = seal(routing, oncall, device, params, index)
    if output is not None and not (cache / "fit.json").exists():
        raise FileNotFoundError("Record features before scoring")
    cache.mkdir(parents=True, exist_ok=True)
    save_or_check(cache / "fit.json", check)
    items = [text for _, text, _ in data["test"]]
    q = collect(root, cache, device, pace, items, output is not None)
    if output is None:
        return
    x = features(unit(q - chooser.center), chooser.prototypes.shape[1])
    answers = {k: classify(x, *wb) for k, wb in params.items()}
    if fingerprint(params) != check["parameters"]:
        raise ValueError("Weights changed during evaluation")
    metrics = summarize(predictions, targets(data["train"]), index, answers, targets(data["test"]))
    output.mkdir(parents=True)
    for key, group in zip(("train", "dev", "test"), (predictions, dev, answers), strict=True):
        csv_out(output / (key + ".csv"), make_table(data[key], group))
    (output / "summary.json").write_bytes(
        (json.dumps(metrics, indent=2, allow_nan=False) + "\n").encode("utf8")
    )
    print("Locked objective met", metrics["passed"], "Selected", index)
    for k, row in metrics["test"].items():
        print(k, row["correct"], "correct", row["fixed"], "newly right", row["broken"], "newly wrong")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("record", "score"))
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    for k in ("direct", "routing", "oncall", "cache"):
        cli.add_argument(
            "--" + k, type=Path, default=Path("cache") / ("rejection" if k == "cache" else k)
        )
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--pause", type=float, default=0.0)
    cli.add_argument("--out", type=Path)
    a = cli.parse_args()
    if not 0 <= a.pause <= 120 or ((a.mode == "score") != (a.out is not None)):
        cli.error("Supply --out for scoring only. Pause range is 0 through 120.")
    run(
        a.assets, a.direct, a.routing, a.oncall, a.cache, a.device, lambda: time.sleep(a.pause), a.out
    )


if __name__ == "__main__":
    main()
