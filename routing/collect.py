"""Record a locked numerical edit bank, an unlabelled routing pass and paired probes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from direct.core import JOBS
from direct.run import Machine, atomic_npz, configuration, paths, write_new
from hive.fastweights import Features
from hive.intent_data import digest
from hive.online_data import FeatureReader

from .policy import Router, Support, normalize
from .split import MANIFEST, checked


def neutral(text):
    return f"Read the message. What does the customer want?\nMessage: {text}\nIntent:"


def embed(machine, items):
    chunks = []
    with FeatureReader(machine.core) as capture:
        for i in range(0, len(items), 16):
            machine.pace()
            batch = machine.encode([neutral(q) for q in items[i : i + 16]])
            chunks.append(capture(batch).residual)
    return normalize(np.vstack(chunks), machine.core.norm.weight.detach().cpu().numpy(), machine.eps)


def source():
    sha = hashlib.sha256()
    for filename in ("split.py", "policy.py", "collect.py"):
        sha.update(Path(__file__).with_name(filename).read_text(encoding="utf8").encode())
    return sha.hexdigest()


def save_or_check(file, values):
    if not file.exists():
        write_new(file, values)
    if json.loads(file.read_bytes()) != values:
        raise ValueError(f"Changed run settings or cached state in {file.name}")


def support(direct, j, rows):
    path = paths(direct, j)[0]
    if digest(path) != json.loads((direct / "frozen.json").read_bytes())[j]:
        raise ValueError("Direct support changed")
    with np.load(path, allow_pickle=False) as a:
        return Support.make(a, rows)


def edit_file(cache, j):
    return cache / "edits" / f"{j:02}.npz"


def frozen_inputs(cache, direct):
    return dict(
        tools=[digest(edit_file(cache, j)) for j in range(JOBS)],
        router=digest(cache / "support.npz"),
        direct=digest(direct / "frozen.json"),
        manifest=digest(MANIFEST),
        code=source(),
    )


def require_frozen(cache, direct):
    frozen = frozen_inputs(cache, direct)
    if json.loads((cache / "frozen.json").read_bytes()) != frozen:
        raise ValueError("Changed after freeze")


def fit(machine, cache, direct, table):
    for j, rows in enumerate(table):
        path = edit_file(cache, j)
        if path.exists():
            continue
        if (cache / "frozen.json").exists():
            raise ValueError("Cannot repair a frozen bank in place")
        data = support(direct, j, rows)
        writer_steps, writer = data.write(machine, j, False)
        blind_steps, blind = data.write(machine, j, True)
        with np.load(paths(direct, j)[0], allow_pickle=False) as original:
            if not np.array_equal(blind_steps[0], original["proposals"][0]):
                raise ValueError("Identical first prompt and RNG gave different proposals")
        atomic_npz(
            path,
            writer_steps=writer_steps,
            writer=writer,
            blind_steps=blind_steps,
            blind=blind,
            mu=data.adjusted.mu,
        )
        print("Fitted", j + 1, "of", JOBS, flush=True)
    refs = cache / "support.npz"
    if not refs.exists():
        if (cache / "frozen.json").exists():
            raise ValueError("Missing support data")
        questions = [q for rows in table for _, q, _ in rows]
        y = np.array([2 * j + y for j, rows in enumerate(table) for _, _, y in rows])
        vectors = embed(machine, questions)
        atomic_npz(refs, features=vectors, y=y)
    save_or_check(cache / "frozen.json", frozen_inputs(cache, direct))


def router(cache):
    with np.load(cache / "support.npz", allow_pickle=False) as support_set:
        return Router.fit(support_set["features"], support_set["y"])


def query_routes(machine, cache, questions):
    """The input contains no query labels, source IDs or known task IDs."""
    path = cache / "routing.npz"
    chooser = router(cache)
    if not path.exists():
        h = embed(machine, questions)
        atomic_npz(path, vectors=h, caller=chooser.predict(h), nearest=chooser.nearest(h))
    with np.load(path, allow_pickle=False) as f:
        if not np.array_equal(chooser.predict(f["vectors"]), f["caller"]):
            raise ValueError("Different routes")
        return f["caller"] // 2


def record(machine, cache, direct, table, jobs, questions, chosen, actual):
    # Selected-pair pass first. True-pair diagnostics reuse these rows, with
    # supplemental calls only for misroutes. No labels return to fit or routing.
    for j, names in enumerate(jobs):
        dest = cache / "eval" / f"{j:02}.npz"
        if dest.exists():
            continue
        called = np.flatnonzero(chosen == j)
        extra = np.flatnonzero((chosen != j) & (actual == j))
        ids = np.concatenate((called, extra))
        samples = [questions[k] for k in ids]
        shards = [
            machine.features([questions[k] for k in ix], names) for ix in (called, extra) if len(ix)
        ]
        x = Features(np.vstack([p.z for p in shards]), np.vstack([p.residual for p in shards]))
        probe = int(np.flatnonzero(actual[ids] == j)[0])
        data = support(direct, j, table[j])
        with np.load(edit_file(cache, j), allow_pickle=False) as state:
            c = state["writer"].copy()
        live = machine.live(names, [samples[probe]], data.basis, c)
        restored = machine.restored()
        atomic_npz(
            dest, ids=ids, z=x.z, residual=x.residual, probe=probe, live=live, restored=restored
        )
        print("Checked", j + 1, "of", JOBS, flush=True)


def collect(root, direct, cache, device, pace=lambda: None):
    import torch

    expected = configuration(device)
    if json.loads((direct / "environment.json").read_bytes()) != expected:
        raise ValueError("Use the same device and environment as direct.run")
    jobs, table, fresh = checked(root)
    cache.mkdir(parents=True, exist_ok=True)
    save_or_check(
        cache / "environment.json",
        {**expected, "routing": source(), "direct": digest(direct / "frozen.json")},
    )
    machine = Machine(root, device, pace)
    with torch.inference_mode():
        fit(machine, cache, direct, table)
        questions = [q for _, q, _ in fresh]
        chosen = query_routes(machine, cache, questions)
        save_or_check(cache / "route-lock.json", dict(digest=digest(cache / "routing.npz")))
        print("All routes locked", flush=True)
        actual = np.array([y // 2 for _, _, y in fresh])
        record(machine, cache, direct, table, jobs, questions, chosen, actual)
        save_or_check(
            cache / "checked.json", [digest(cache / "eval" / f"{j:02}.npz") for j in range(JOBS)]
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--direct", type=Path, default=Path("cache/direct"))
    cli.add_argument("--cache", type=Path, default=Path("cache/routing"))
    cli.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    cli.add_argument("--pause", type=float, default=0.0)
    a = cli.parse_args()
    if a.pause < 0:
        cli.error("Need a nonnegative pause")
    collect(a.assets, a.direct, a.cache, a.device, lambda: time.sleep(a.pause))
