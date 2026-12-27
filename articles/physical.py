"""Check cached article predictions against temporary live final-projection writes."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch

from direct.run import Machine
from hive.intent_data import digest
from hive.live_check import merged
from scope.study import write_new
from . import adapt, source
from .features import Vocabulary, capture, gradients

GROUPS, ARTICLES, BLOCK = 2, 4, 2
SHARED, LOCAL = 0.003, 0.01
PREDICT = slice(31, 127)


def _original(engine, blocks, vocab):
    """Keep the original normalized output from the short-context capture pass."""
    short = []

    def save(module, args, result):
        h = result.last_hidden_state
        if h.shape[:2] == (ARTICLES * source.BLOCKS, source.WIDTH):
            short.append(
                h.reshape(ARTICLES, source.BLOCKS, source.WIDTH, -1)[:, BLOCK, PREDICT].clone()
            )

    handle = engine.core.register_forward_hook(save)
    try:
        feat = capture(engine, blocks, vocab)
    finally:
        handle.remove()
    if len(short) != 1:
        raise ValueError("Expected exactly one short-context model pass")
    return feat, short[0]


def _installed(engine, tokens, delta):
    """Return the actual normalized output and count representable weight changes."""
    if not torch.isfinite(delta).all():
        raise ArithmeticError("Nonfinite article update")
    engine.pace()
    try:
        with merged(engine.weight, delta):
            if not torch.isfinite(engine.weight).all():
                raise ArithmeticError("Nonfinite installed weight")
            changed = int(torch.count_nonzero(engine.weight != engine.original))
            hidden = engine.core(input_ids=tokens, use_cache=False).last_hidden_state
            return hidden[:, PREDICT].clone(), changed
    finally:
        if not engine.restored():
            raise RuntimeError("Article update was not restored")


def _compare(engine, vocab, residual, targets, hidden, changes):
    """Check all target losses and winners without storing full-vocabulary scores."""
    if hidden.shape != residual.shape or hidden.shape[:2] != targets.shape:
        raise ValueError("Misaligned article predictions")
    cached_loss, cached_top = adapt.measures(residual, targets, vocab)
    # Use the actual LM head and normalized output. Drop padded vocabulary
    # rows before normalization. Project one article at a time to bound memory.
    errors, different = [], []
    for h, y, expected, winner in zip(hidden, targets, cached_loss, cached_top, strict=True):
        logits = engine.model.lm_head(h).index_select(1, vocab.ids)
        logp = torch.log_softmax(logits, dim=1)
        loss = -logp.gather(1, y[:, None]).flatten().double()
        errors.append((loss - expected).abs().max())
        different.append((logp.argmax(1) != winner).sum())
    maximum = torch.stack(errors).max()
    if not torch.isfinite(maximum):
        raise ArithmeticError("Nonfinite article loss comparison")
    if not engine.restored():
        raise RuntimeError("Unexpected weight after article replay")
    return dict(
        targets=targets.numel(),
        winner_disagreements=int(torch.stack(different).sum()),
        max_abs_loss=float(maximum),
        changed_weights=changes,
        restored=True,
    )


@torch.inference_mode()
def verify(engine, vocab, blocks):
    """Compare the third block of four articles using only the first two for updates."""
    if tuple(blocks.shape) != (ARTICLES, source.BLOCKS, source.WIDTH):
        raise ValueError("Expected four articles with four 128-token blocks each")
    if not engine.restored():
        raise RuntimeError("Expected the original model")
    feat, original = _original(engine, blocks, vocab)
    tokens = torch.as_tensor(blocks[:, BLOCK], device=engine.dev, dtype=torch.long).contiguous()
    y = feat.target[:, BLOCK]
    if not torch.equal(vocab.indices(tokens[:, 32:]), y):
        raise ValueError("Wrong article targets")
    r = feat.residual[:, BLOCK]
    unchanged = _compare(engine, vocab, r, y, original, [0])

    engine.pace()
    g = gradients(feat, vocab)
    updates = adapt.at(feat, g, BLOCK, "center")
    effects = updates.proposals(feat.inputs[:, BLOCK])

    # Compare the factorized score path to independent dense parameter edits.
    actual, count = _installed(engine, tokens, updates.dense(SHARED).sum(0))
    shared = _compare(engine, vocab, r + SHARED * effects.sum(1), y, actual, [count])

    matrices = updates.dense(LOCAL)
    outputs, counts = [], []
    for i in range(ARTICLES):
        actual, count = _installed(engine, tokens[i : i + 1], matrices[i])
        outputs.append(actual)
        counts.append(count)
    local = _compare(engine, vocab, r + LOCAL * adapt.own(effects), y, torch.cat(outputs), counts)
    return dict(unchanged=unchanged, shared=shared, local=local)


def main(args):
    from .study import verify_lock

    if args.out.exists() or not 0 <= args.pause <= 60:
        raise ValueError("Choose a fresh path and a valid pause")
    stamp = digest(args.lock)
    verify_lock(args.lock)
    engine = Machine(args.assets, args.device, lambda: time.sleep(args.pause))
    vocab = Vocabulary(engine)
    _, evaluation, _ = source.select(engine.tokenizer)
    if evaluation.shape != (source.EVALUATION, source.BLOCKS, source.WIDTH):
        raise ValueError("Wrong evaluation partition")
    groups = []
    for i in range(GROUPS):
        start = i * ARTICLES
        groups.append(verify(engine, vocab, evaluation[start : start + ARTICLES]))
    if not engine.restored() or digest(args.lock) != stamp:
        raise RuntimeError("Model or lock changed during physical verification")
    record = dict(
        lock=stamp,
        device=args.device,
        torch=str(torch.__version__),
        block=BLOCK,
        strengths=dict(shared=SHARED, local=LOCAL),
        groups=groups,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_new(args.out, record)
    print(record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--pause", type=float, default=0)
    p.add_argument("--lock", type=Path, default=Path("results/articles/lock.json"))
    p.add_argument("--out", type=Path, default=Path("runs/articles/physical.json"))
    main(p.parse_args())
