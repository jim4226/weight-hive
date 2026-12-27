"""Try a local intent classifier. It never executes the action named by a label."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .compare import ACTIVE, WIDTH
from .evaluate import support_indices
from .head_eval import update
from .heads import Heads
from .intent_data import SEEDS, examples
from .online import BLOCK, Parent
from .online_data import FeatureReader, GROUPS, LABELS, read_cache
from .workbench import Workbench


def warm(cache, root, n=0, seed=11, guard=True, mode="confirmed"):
    """Optionally learn from an offline public stream. Return sums, never its rows."""
    if n not in (0, 96, 384) or seed not in SEEDS or mode not in ("confirmed", "trust", "frozen"):
        raise ValueError("unsupported warm start")
    decoder, gamma, anchors, x, _, _, _ = read_cache(cache)
    parent = Parent.create(decoder, gamma, anchors)
    tools = Heads(parent, guard=guard)
    if n:
        y = np.array(examples(root, "train", LABELS)[1]) if mode == "confirmed" else None
        ids = support_indices(seed, len(x.z), n)
        for i in range(0, n, BLOCK):
            s = ids[i : i + BLOCK]
            update(tools, parent.embed(x.select(s)), None if y is None else y[s], mode)
    return tools


def issue(bank, v, forced=None):
    """Stage one vector. A forced call is a read-only inspection."""
    if len(v) != 1 or bank.pending is not None:
        raise ValueError("resolve one request at a time")
    frozen = int(bank.initial(v)[0])
    locked = bool(bank.guard and frozen >= ACTIVE and forced is None)
    result = int(bank.begin(v)[0]) if forced is None else int(bank.call(forced, v)[0])
    topic = bank.groups[result // WIDTH] if result < ACTIVE else None
    consulted = [] if locked else ([forced] if forced else list(bank.groups))
    return dict(
        initial=bank.labels[frozen],
        answer=bank.labels[result],
        winner=topic,
        consulted=consulted,
        protected=locked,
        changed=result != frozen,
    )


def observe(bank, mode, feedback):
    """Live rounds are single-example updates and aren't part of benchmark scores."""
    if bank.pending is None:
        raise RuntimeError("no answer pending")
    active = bool(bank.pending[1][0] < ACTIVE)
    if mode == "trust" or (mode == "confirmed" and feedback == "y"):
        bank.finish([True])
        return "updated" if active else "no write on a control label"
    bank.discard()
    return "discarded"


def session(bank, vectorize, mode, forced, queries, read=input, show=print):
    """Accept independent interactive messages or a reproducible read-only list."""
    bench = Workbench(bank)
    try:
        return _session(bench, vectorize, mode, forced, queries, read, show)
    finally:
        bench.release()


def _session(bench, vectorize, mode, forced, queries, read, show):
    interactive = not queries
    if interactive:
        show(
            "Local classification only. Type :help for commands or :quit to exit. No external actions."
        )
        if forced:
            show("Inspecting a single tool. No updates.")
        elif mode == "trust":
            show("Experimental. Trusting all in-scope guesses can reinforce errors.")
    iterator = iter(queries)
    while True:
        bank = bench.current
        try:
            line = (read(f"{bench.active} > ") if interactive else next(iterator)).strip()
        except (EOFError, StopIteration):
            break
        if not line:
            continue
        if interactive and line == ":quit":
            break
        if interactive and line.startswith(":"):
            op, _, arg = line.partition(" ")
            arg = arg.strip()
            if op == ":state" and not arg:
                show(json.dumps(bank.describe(), indent=2))
            elif op == ":compare":
                if not 1 <= len(arg) <= 800:
                    show("Supply a request of 1 to 800 characters after :compare.")
                else:
                    show(json.dumps(bench.compare(vectorize(arg), forced)))
            else:
                try:
                    show(bench.command(op, arg))
                except ValueError as error:
                    show(str(error))
            continue
        if len(line) > 800:
            show("Limit each request to 800 characters.")
            continue
        answer = issue(bank, vectorize(line), forced)
        show(json.dumps(answer))
        if not interactive or forced:
            bank.discard()
            continue
        feedback = ""
        if mode == "confirmed" and bank.pending[1][0] < ACTIVE:
            try:
                feedback = read("Was that right? [y/N/skip] ").strip().casefold()
                if feedback == "yes":
                    feedback = "y"
            except EOFError:
                bank.discard()
                break
        if mode == "trust" or (mode == "confirmed" and feedback == "y"):
            bench.checkpoint()
        show(observe(bank, mode, feedback))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    cli.add_argument("--cache", type=Path, default=Path("cache/online"))
    cli.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    cli.add_argument(
        "--warm",
        type=int,
        default=0,
        choices=[0, 96, 384],
        help="number of earlier public training answers",
    )
    cli.add_argument("--seed", type=int, default=11, choices=SEEDS)
    cli.add_argument("--mode", choices=["confirmed", "frozen", "trust"], default="confirmed")
    cli.add_argument("--no-guard", action="store_true", help="allow overrides on control labels")
    cli.add_argument("--tool", choices=GROUPS, help="inspect one local head, read only")
    cli.add_argument("--query", action="append", default=[], help="read-only request, repeatable")
    args = cli.parse_args()
    if not (args.cache / "run.json").is_file():
        cli.error("prepare the online cache with python -m hive.online_data first")
    from .extract import encode, load
    import torch

    dev = torch.device(args.device)
    bank = warm(args.cache, args.assets, args.warm, args.seed, not args.no_guard, args.mode)
    model, tok, _ = load(args.assets, dev)
    with torch.inference_mode(), FeatureReader(model.model) as capture:

        def vectorize(q):
            return bank.parent.embed(capture(encode(tok, [q], 0, dev, LABELS)))

        try:
            session(bank, vectorize, args.mode, args.tool, args.query)
        finally:
            bank.reset()


if __name__ == "__main__":
    main()
