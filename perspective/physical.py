"""Check the candidate shared edit with an actual in-memory transformer pass."""

from pathlib import Path
import time

import numpy as np

from direct.run import Machine
from hive.intent_data import digest
from hive.online_data import FeatureReader
from scope.study import write_new
from hive.live_check import merged

from . import data, model, study
from .capture import BATCH, encode, prompt

SIZE = 512


def shifted(machine, texts, slots, delta):
    torch = machine.torch
    patch = torch.zeros_like(machine.weight)
    idx = torch.as_tensor(slots, device=machine.dev)
    patch[:, idx] = torch.as_tensor(delta, device=machine.dev, dtype=patch.dtype)
    if not torch.isfinite(patch).all():
        raise ValueError("Non-finite proposed edit")
    machine.restored()
    r, z = [], []
    with merged(machine.weight, patch):
        real = machine.weight - machine.original
        changed = int(torch.count_nonzero(real))
        norm = float(torch.linalg.vector_norm(real) / torch.linalg.vector_norm(machine.original))
        if not 0 < norm < np.inf or not changed:
            raise ValueError("Invalid model change")
        with FeatureReader(machine.core) as capture:
            for i in range(0, len(texts), BATCH):
                machine.pace()
                got = capture(machine.encode([prompt(q) for q in texts[i : i + BATCH]]))
                r.append(got.residual)
                z.append(got.z)
    return (
        np.vstack(r),
        np.vstack(z),
        dict(changed=changed, relative_norm=norm, restored=machine.restored()),
    )


def check(args):
    if args.out.exists() or not 0 <= args.pause <= 120:
        raise ValueError("Use a new destination and a finite nonnegative delay")
    _, _, parts = data.load(args.root)
    plan, state = study.validate_lock(args.lock, args.cache, parts)
    # These are the first 512 after sorting by the fixed, salted comment hash.
    # Neither sorting nor chosen readers depend on correct or predicted labels.
    samples = parts["test"][:SIZE]
    row, readers = study.participant_indices(samples)
    texts = [item.text for item in samples]
    enc = model.Encoding.restore(state)
    acts = study.arrays(state, "main_")
    delta = enc.lift(state["initial"], state["patch"])
    machine = Machine(args.assets, args.device, lambda: time.sleep(args.pause))
    with machine.torch.inference_mode():
        before = encode(machine, texts)
        changed, received, meta = shifted(machine, texts, enc.coords.slots, delta)
    if not np.array_equal(received, before["z"]):
        raise ValueError("Input to final projection changed")
    plain, z = enc.features(before)
    guess = model.classify(plain, state["initial"]) + z @ state["patch"]
    # The midpoint precedes the only modified parameter.
    actual = model.classify(enc.features(dict(before, x=changed))[0], state["initial"])
    drift = actual - guess
    drift -= drift.mean(axis=1, keepdims=True)
    result = dict(
        lock=digest(args.lock),
        torch=str(machine.torch.__version__),
        device=args.device,
        selected=plan["installed"],
        comments=len(samples),
        judgments=len(row),
        **meta,
        max_centered_logit_difference=float(np.abs(drift).max()),
        top_changed=int((guess.argmax(1) != actual.argmax(1)).sum()),
    )
    if plan["installed"]:
        target, pred = model.decide(guess[row], readers, acts)
        outcome, calls = model.decide(actual[row], readers, acts)
        result.update(
            routed_changed=int((target != outcome).sum()), calls_changed=int((pred != calls).sum())
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.out, result)
    print(result)


if __name__ == "__main__":
    cli = study.parser()
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--pause", type=float, default=0)
    cli.add_argument("--out", type=Path, default=Path("runs/reader/physical.json"))
    check(cli.parse_args())
