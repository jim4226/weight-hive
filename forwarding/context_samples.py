"""Capture fixed-length ordinary prose for one calibration set and a disjoint test."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np

from direct.run import Machine, atomic_npz
from hive.intent_data import digest, REVISION
from hive.online_data import FeatureReader
from scope.study import write_new
from . import prose

TEST_SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
TEST_SIZE = 732610
TEST_URL = prose.SOURCE.replace("/validation-", "/test-")
TEST_N, TEST_SEED = 1024, 481983
HERE = Path(__file__).parent


def prepare_test(path):
    if not path.exists():
        import hashlib

        with urlopen(TEST_URL, timeout=90) as response:
            raw = response.read(TEST_SIZE + 1)
        if len(raw) != TEST_SIZE or hashlib.sha256(raw).hexdigest() != TEST_SHA:
            raise ValueError("Wrong test source bytes")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    if digest(path) != TEST_SHA:
        raise ValueError("Test sample source changed")


def independent(encoded, calibration, *, count=TEST_N, width=prose.TOKENS):
    prior = {tuple(s[:width]) for s in calibration if len(s) > width}
    rows = [s for s in encoded if len(s) > width]
    freq = Counter(tuple(s[:width]) for s in rows)
    unique = [s for s in rows if freq[tuple(s[:width])] == 1 and tuple(s[:width]) not in prior]
    sel = np.random.default_rng(TEST_SEED).choice(len(unique), count, replace=False)
    chosen = np.asarray([unique[i][: width + 1] for i in sel], dtype=np.int64)
    return chosen[:, :width], chosen[:, width], len(unique)


def parts(args):
    base = args.source / "validation.parquet"
    test = args.source / "test.parquet"
    if digest(base) != prose.ARCHIVE_SHA:
        raise ValueError("Original source changed")
    if args.stage == "test":
        if args.lock is None:
            raise ValueError("Supply the pre-test record")
        from .context_study import check_freeze

        check_freeze(args.lock, args.dest)
        prepare_test(test)
    return base, test


def capture(args):
    if not 0 <= args.pause <= 120:
        raise ValueError("Invalid pause")
    args.dest.mkdir(parents=True, exist_ok=True)
    name = args.dest / (args.stage + ".npz")
    info = name.with_suffix(".json")
    if name.exists() or info.exists():
        raise FileExistsError("Use a fresh slot")
    base, test = parts(args)
    import pyarrow.parquet as pq

    engine = Machine(args.assets, args.device, lambda: time.sleep(args.pause))

    def encode(path):
        texts = pq.read_table(path, columns=["text"], use_threads=False)["text"].to_pylist()
        return [engine.tokenizer.encode(s, add_special_tokens=False) for s in texts if s.strip()]

    prior = encode(base)
    if args.stage == "test":
        x, y, count = independent(encode(test), prior)
    else:
        x, y, count = prose.sample(prior)
    print(args.stage, len(x), "of", count, "unique usable prefixes", flush=True)
    all_rows = []
    with engine.torch.inference_mode(), FeatureReader(engine.core) as extract:
        for start in range(0, len(x), prose.BATCH):
            engine.pace()
            batch = engine.torch.as_tensor(x[start : start + prose.BATCH], device=engine.dev)
            all_rows.append(extract(dict(input_ids=batch)))
    if engine.restored() is not True:
        raise ArithmeticError("The original weights changed")
    r = np.vstack([e.residual for e in all_rows])
    z = np.vstack([e.z for e in all_rows])
    if not np.isfinite(r).all() or not np.isfinite(z).all():
        raise ValueError("Nonfinite activations")
    vocab = np.asarray(sorted(set(engine.tokenizer.get_vocab().values())))
    indices = np.searchsorted(vocab, y)
    if not np.array_equal(vocab[indices], y):
        raise ValueError("Token not in vocabulary")
    atomic_npz(name, r=r, z=z, target=indices)
    report = dict(
        rows=len(y),
        eligible=count,
        split=args.stage,
        revision=REVISION,
        device=args.device,
        torch=str(engine.torch.__version__),
        validation=digest(base),
        test=digest(test) if args.stage == "test" else None,
        code=digest(Path(__file__)),
        archive=digest(name),
        plan=digest(args.lock) if args.stage == "test" else None,
    )
    write_new(info, report)
    print("Captured", report["archive"])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["calibration", "test"])
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--dest", type=Path, default=Path("cache/context"))
    p.add_argument("--source", type=Path, default=Path("cache/prose"))
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    p.add_argument("--pause", type=float, default=0)
    p.add_argument("--lock", type=Path)
    return p


if __name__ == "__main__":
    capture(parser().parse_args())
