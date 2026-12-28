"""Numerical sensitivity of the original Qwen 1.5B checked trajectories.

Each feature batch belongs to a single task, display and role. Neither forecast
mode needs access to the grading labels. The earlier results are already public.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from direct.run import atomic_npz
from prospect import capture, large, pace, plan, predict, scale, seal, stream, tasks
from prospect.decide import Voter
from prospect.edit import convert
from prospect.fetch import ROOT

VERSION = "WH-layoutcheck-1"
MODES = ("bf16", "fp32")
BLOCKS = (16, 16, 16, 48)
BATCH = 8
PUBLIC = Path("results/layoutcheck")
OUT = Path("runs/layoutcheck")
LOCK = PUBLIC / "protocol.json"
SEAL = PUBLIC / "commitment.json"
CACHE = ROOT / "isolated"
CHECKED = plan.TRAJECTORIES.index("checked")


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() == data:
        return
    with path.open("xb") as f:
        f.write(data)


def protocol():
    src = Path("layoutcheck")
    files = [*src.glob("*.py"), src / "plan.md"]
    return tasks.serialize(
        {
            "version": VERSION,
            "upstream": large.check(),
            "original": capture.sha(large.SEAL),
            "blocks": BLOCKS,
            "batch": BATCH,
            "files": {p.as_posix(): capture.sha(p) for p in sorted(files)},
        }
    )


def check():
    if protocol() != LOCK.read_bytes():
        raise ValueError("Changed layout-check protocol")
    return capture.sha(LOCK)


def batches(lengths):
    """Length sorting never crosses the boundaries of the four data roles."""
    if tuple(lengths.shape) != (2, sum(BLOCKS)) or any(n % BATCH for n in BLOCKS):
        raise ValueError("Wrong feature partition")
    for j, row in enumerate(lengths):
        start = 0
        for n in BLOCKS:
            order = start + np.argsort(row[start : start + n], kind="stable")
            for pos in range(0, n, BATCH):
                yield j, order[pos : pos + BATCH]
            start += n


def _embed_float(module, args, output):
    return output.float()


def promote(core):
    """Upcast every block. Only the frozen lookup table stays in storage dtype."""
    core.layers.float()
    core.norm.float()
    core.rotary_emb.float()
    core.embed_tokens.register_forward_hook(_embed_float)
    for name, p in core.named_parameters():
        if not name.startswith("embed_tokens.") and p.dtype != p.float().dtype:
            raise ValueError("Parameter still in reduced precision: " + name)


def capture_one(m, unit):
    from hive.online_data import FeatureReader

    n = sum(BLOCKS)
    texts = [capture.prompt(unit, i, j) for j in (0, 1) for i in range(n)]
    ids = m.tokenizer(texts, add_special_tokens=False)["input_ids"]
    lengths = np.asarray([len(s) for s in ids]).reshape(2, n)
    z = np.empty((2, n, scale.INTERMEDIATE), dtype=np.float32)
    r = np.empty((2, n, scale.HIDDEN), dtype=np.float32)
    with m.torch.inference_mode(), FeatureReader(m.core) as reader:
        for j, idx in batches(lengths):
            encoded = m.encode([texts[n * j + i] for i in idx])
            if encoded.input_ids.shape[1] > 2048:
                raise ValueError("Oversized prompt")
            f = reader(encoded)
            z[j, idx], r[j, idx] = f.z, f.residual
    return {"z": z, "r": r, "d": m.d, "eps": m.eps}


def unpack(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def name(mode, i):
    return CACHE / mode / f"features-{i:03d}.npz"


def feature_id(mode, i, lock):
    return tasks.hashed([mode, i, lock, capture.identifier(i)])


def feature_stamp(mode, lock):
    return tasks.hashed([lock, mode, *[capture.sha(name(mode, i)) for i in plan.STUDY]])


def banks(mode, m, lock):
    units = tasks.load("inputs")
    x, q = {}, {}
    start = time.monotonic()
    for i in plan.STUDY:
        p = name(mode, i)
        source = feature_id(mode, i, lock)
        if not p.exists():
            data = capture_one(m, units[i])
            atomic_npz(p, source=source, **data)
            print(mode, "capture", i, round(time.monotonic() - start, 1), flush=True)
        data = unpack(p)
        if (
            data["source"].item() != source
            or data["z"].shape != (2, 96, scale.INTERMEDIATE)
            or data["r"].shape != (2, 96, scale.HIDDEN)
            or not np.array_equal(data["d"], m.d)
            or float(data["eps"]) != m.eps
        ):
            raise ValueError("Mismatched feature bank")
        view = convert(data)
        x[i], q[i] = view.part(slice(0, 48)), view.part(slice(48, 96))
    return x, q, feature_stamp(mode, lock)


def episode(spec, x, y, q, limit, voter):
    fold, seed, j, panel, order = spec
    h = stream.play(
        "checked",
        {i: x[i] for i in order},
        {i: y[i] for i in order},
        order,
        predict.sample(fold, seed),
        j,
        limit,
        voter,
        fold,
        seed,
    )
    past, unseen = predict.history_predictions(h, q, panel, order, j)
    return {
        "decisions": np.asarray([r.row() for r in h.records], dtype=np.uint8),
        "panel": unseen,
        "old": past,
    }


def path(mode, k):
    return CACHE / mode / f"pred-{k:03d}.npz"


def run(mode, assets):
    lock = check()
    m = scale.start(assets, "cuda")
    if mode == "fp32":
        promote(m.core)
        m.torch.cuda.empty_cache()
    elif mode != "bf16":
        raise ValueError("Invalid precision")
    pace.throttle(m)
    voter = Voter(m)
    limit = 0.02 * float(m.weight.double().norm()) / np.linalg.norm(voter.axis)
    x, q, stamp = banks(mode, m, lock)
    y = {
        i: np.asarray(t)
        for i, t in enumerate(tasks.load("practice"))
        if i in plan.STUDY
    }
    start = time.monotonic()
    for k, spec in enumerate(plan.runs(), 1):
        p = path(mode, k)
        if not p.exists():
            result = episode(spec, x, y, q, limit, voter)
            m.restored()
            atomic_npz(p, **result, stamp=stamp, index=k)
        checked_run(unpack(p), k, stamp)
        print(
            mode,
            k,
            "of 80",
            round(time.monotonic() - start, 2),
            voter.features.cache_info(),
            flush=True,
        )
    print("Peak MB", round(m.torch.cuda.max_memory_allocated() / 1e6, 2), flush=True)


def checked_run(row, k, stamp):
    if row["stamp"].item() != stamp or int(row["index"]) != k:
        raise ValueError("Changed data or index")
    for key, shape in (
        ("old", (4, 44, 48)),
        ("panel", (5, 11, 48)),
        ("decisions", (44, 10)),
    ):
        a = row[key]
        if (
            a.dtype != np.uint8
            or a.shape != shape
            or (key != "decisions" and a.max() > 1)
        ):
            raise ValueError("Invalid field " + key)
    for t, scores in enumerate(row["decisions"]):
        vote, act = map(int, scores[:2])
        if vote > 2 or max(scores[2:]) > 16 or (not t and any(scores[[4, 5, 8, 9]])):
            raise ValueError("Invalid probe")
        if stream.Report(*map(int, scores[6:])).accept(vote) != act:
            raise ValueError("Invalid gate")
        before, immediate, final, _ = row["old"][:, t]
        if (act == 0 and not np.array_equal(before, immediate)) or (
            act == 2 and not np.array_equal(immediate, final)
        ):
            raise ValueError("Invalid deployed prediction")
    return {key: row[key] for key in ("decisions", "panel", "old")}


def original(k):
    hashes = json.loads(large.SEAL.read_bytes())["experiments"]["large"]
    row = seal.load("large", k)
    if seal.digest(row) != hashes["hashes"][k]:
        raise ValueError("Original prediction changed")
    projected = {key: row[key][CHECKED] for key in ("decisions", "panel", "old")}
    return checked_run(
        dict(**projected, index=row["index"], stamp=row["stamp"]), k, hashes["source"]
    )


def load(mode, k):
    if not 1 <= k <= 80 or mode not in ("original", *MODES):
        raise ValueError("Unknown study index")
    if mode == "original":
        return original(k)
    entry = json.loads(SEAL.read_bytes())["modes"][mode]
    row = unpack(path(mode, k))
    if seal.digest(row) != entry["predictions"][k - 1]:
        raise ValueError("Changed isolated result")
    return checked_run(row, k, entry["features"])


def commitment():
    lock = check()
    for k in range(1, 81):
        original(k)
    modes = {}
    for mode in MODES:
        stamp = feature_stamp(mode, lock)
        hashes = []
        baseline = {}
        for k, (_, _, j, panel, order) in enumerate(plan.runs(), 1):
            row = unpack(path(mode, k))
            checked_run(row, k, stamp)
            hashes.append(seal.digest(row))
            for i, r in zip(panel, row["panel"][0], strict=True):
                if not np.array_equal(baseline.setdefault((i, j), r), r):
                    raise ValueError("Changed baseline on panel")
            first = order[0]
            pred = row["old"][0, 0]
            if not np.array_equal(baseline.setdefault((first, j), pred), pred):
                raise ValueError("Changed first visit")
        if len(baseline) != 110 or len(hashes) != 80:
            raise ValueError("Incomplete run")
        modes[mode] = {"features": stamp, "predictions": hashes}
    return tasks.serialize(
        {
            "version": VERSION,
            "protocol": lock,
            "original": capture.sha(large.SEAL),
            "modes": modes,
        }
    )


def verify():
    if commitment() != SEAL.read_bytes():
        raise ValueError("Isolated predictions changed")
    return capture.sha(SEAL)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("register", "predict", "seal", "verify"))
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--mode", choices=MODES)
    opts = cli.parse_args()
    if opts.stage == "register":
        write_once(LOCK, protocol())
        print("Protocol", check())
    elif opts.stage == "predict":
        if not opts.mode:
            cli.error("Predict one mode per process using --mode")
        run(opts.mode, opts.assets)
    elif opts.stage == "seal":
        write_once(SEAL, commitment())
        print("Commitment", capture.sha(SEAL))
    else:
        print("Verified", verify())


if __name__ == "__main__":
    main()
