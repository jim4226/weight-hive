"""Batch-one replay of the six anonymous reading paths. See timing.md."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from articles import adapt, features
from hive.live_check import merged
from . import engine as path, gate, signals

SEED = 510416
MODES = ("leave", "write", "factorized", "blind", "text", "blind_text")
ROUTED = {"blind": "weights", "blind_text": "text"}


def _clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter_ns()


def _cached(core, ids, keys, past=None):
    """Capture the pre-normalization residual and preserve just this request's KV."""
    found, handles = {}, []

    def save(name):
        def hook(module, args):
            found[name] = args[0].detach()

        return hook

    try:
        handles.append(core.norm.register_forward_pre_hook(save("r")))
        if keys:
            down = core.layers[-1].mlp.down_proj
            handles.append(down.register_forward_pre_hook(save("z")))
        result = core(input_ids=ids, past_key_values=past, use_cache=True)
        if result.past_key_values is None:
            raise RuntimeError("Missing within-request attention cache")
        return found["r"], found.get("z"), result.past_key_values
    finally:
        for handle in handles:
            handle.remove()


def _lexical(profile, ids):
    """The count cosine in signals.extract can run before any transformer pass."""
    tokens, counts = np.unique(ids, return_counts=True)
    _, left, right = np.intersect1d(profile.tokens, tokens, assume_unique=True, return_indices=True)
    query = signals._unit(counts.astype(np.float64))
    return np.clip(profile.weights[left] @ query[right], 0.0, 1.0)


def _route(engine, vocab, tool, model, kind, prefix):
    """Decide from one detached prefix, then keep only the relevant branch's KV."""
    if prefix.shape != (1, path.VISIBLE):
        raise ValueError("Only one 32-token prefix may enter the router")
    name = model["chosen"]
    cutoff = model["thresholds"].get(name)
    if name in gate.SINGLES and isinstance(cutoff, str):
        return bool(gate._calls(np.zeros(1), cutoff)[0]), False, None
    if name == "lexical":
        cosine = _lexical(tool.profile, prefix[0])
        return bool(gate._calls(np.array([cosine]), cutoff)[0]), False, None

    ids = path.tokens(prefix, engine.dev, path.VISIBLE)
    r, z, kv = _cached(engine.core, ids, kind == "weights")
    if name != "probe":
        common = path.similarities(tool, prefix, r)
    probe = name in ("full", "probe")
    if probe:
        if kind == "weights":
            other = r + path.STEP * tool.alter(z)
        else:
            replay = torch.cat((tool.enrollment, ids), dim=1)
            h, _, replay_kv = _cached(engine.core, replay, False)
            other = h[:, -path.VISIBLE :]
        gain = path.prefix_advantage(vocab, ids, r, other)

    if name in gate.RIDGES:
        x = np.column_stack((common, gain)) if probe else common
        use = bool(gate._positive(model[name], x)[0])
    else:
        score = gain if name == "probe" else common[:, signals.COLUMNS.index(name)]
        use = bool(gate._calls(score, cutoff)[0])

    if kind == "text" and use:
        # Without a text preview, replay the enrolled IDs with the request.
        cache = (other[:, -1:], None, replay_kv) if probe else None
    else:
        cache = (r[:, -1:], z[:, -1:] if kind == "weights" and use else None, kv)
    return use, probe, cache


def _request(engine, vocab, tool, model, mode, query):
    """Score only the selected path. One 96-token result is returned to the host."""
    call, probe, cache = mode in ("factorized", "text"), False, None
    if mode in ROUTED:
        kind = ROUTED[mode]
        call, probe, cache = _route(
            engine, vocab, tool, model[kind], kind, query[:, : path.VISIBLE].copy()
        )
    alter = call and mode in ("factorized", "blind")
    if cache is None:
        ids = path.tokens(query, engine.dev, 128)
        targets = vocab.indices(ids[:, path.VISIBLE :])
        inputs = ids[:, :-1]
        if call and mode in ("text", "blind_text"):
            inputs = torch.cat((tool.enrollment, inputs), dim=1)
        r, z = features.extract(engine.core, inputs, keys=alter)
        r = r[:, -path.SCORED :]
        if alter:
            z = z[:, -path.SCORED :]
    else:
        # The last visible state predicts the first target. Feed just 95
        # further tokens to obtain the remaining 95 causal predictions.
        last, key, kv = cache
        suffix = path.tokens(query[:, path.VISIBLE :], engine.dev, path.SCORED)
        targets = vocab.indices(suffix)
        r, z, _ = _cached(engine.core, suffix[:, :-1], alter, kv)
        r = torch.cat((last, r), dim=1)
        if alter:
            z = torch.cat((key, z), dim=1)
    if alter:
        r = r + path.STEP * tool.alter(z)
    loss, top = adapt.measures(r, targets, vocab)
    return dict(
        call=call,
        probe=probe,
        correct=int((top == targets).sum()),
        loss=loss.cpu().numpy(),
        top=top.cpu().numpy(),
    )


def _clocked_enroll(engine, vocab, support):
    device = torch.device(engine.dev)
    start = _clock(device)
    text = path.tokens(support, engine.dev, 128).reshape(1, -1)
    store_ns = _clock(device) - start
    start = _clock(device)
    tool = path.enroll(engine, vocab, support)
    enroll_ns = _clock(device) - start
    if not torch.equal(text, tool.enrollment):
        raise ArithmeticError("Mismatched enrollment IDs")
    storage = dict(**tool.bytes_used(), dense=engine.weight.element_size() * engine.weight.numel())
    return tool, dict(store_text_ns=store_ns, enroll_ns=enroll_ns, bytes=storage)


@contextmanager
def _write(engine, tool, setup):
    device = torch.device(engine.dev)
    start = _clock(device)
    delta = tool.change.dense(path.STEP)[0]
    try:
        with merged(engine.weight, delta):
            setup["install_ns"] = _clock(device) - start
            if not torch.isfinite(engine.weight).all():
                raise ArithmeticError("Invalid physical change")
            setup["changed_weights"] = int((engine.weight != engine.original).sum())
            yield
            start = _clock(device)
        setup["restore_ns"] = _clock(device) - start
    finally:
        if not engine.restored():
            raise RuntimeError("Original projection was not restored")
        setup["restored"] = True


def _compare(check, observed, expected):
    check["winner_disagreements"] += int((observed["top"] != expected["top"]).sum())
    difference = float(np.abs(observed["loss"] - expected["loss"]).max())
    check["max_abs_loss"] = max(check["max_abs_loss"], difference)


def _check_pair(engine, vocab, tool, model, queries, answers, checks):
    # Reference gates see all four prefixes in one batch, after timing. Reuse
    # the independent static-path forecasts instead of rerunning each suffix.
    preview = path.preview(engine, vocab, tool, queries[:, : path.VISIBLE].copy())
    for observed, expected in zip(answers["write"], answers["factorized"], strict=True):
        _compare(checks["write"], observed, expected)
    for name, kind in ROUTED.items():
        mask = gate.predict(model[kind], preview[kind])["chosen"]
        alternative = "factorized" if kind == "weights" else "text"
        for i, use in enumerate(mask):
            actual = answers[name][i]
            checks[name]["decision_disagreements"] += int(actual["call"] != use)
            _compare(checks[name], actual, answers[alternative if use else "leave"][i])


def _timed(engine, vocab, tool, model, mode, queries, stats, repeats):
    device = torch.device(engine.dev)
    _request(engine, vocab, tool, model, mode, queries[:1])  # warmup
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    answers = {}
    for rep in range(len(stats["round_ns"])):
        if rep and rep % 3 == 0:
            engine.pace()
        for turn in range(len(queries)):
            i = (turn + rep) % len(queries)
            query = queries[i : i + 1]
            start = _clock(device)
            answer = _request(engine, vocab, tool, model, mode, query)
            ns = _clock(device) - start
            stats["samples"].append(ns)
            stats["round_ns"][rep] += ns
            if rep:
                repeats["decision_disagreements"] += int(answer["call"] != answers[i]["call"])
                _compare(repeats, answer, answers[i])
            else:
                answers[i] = answer
                stats["calls"] += int(answer["call"])
                stats["probes"] += int(answer["probe"])
                stats["correct"] += answer["correct"]
                stats["nll_sum"] += float(answer["loss"].sum())
    if device.type == "cuda":
        extra = torch.cuda.max_memory_allocated(device) - base
        stats["peak_extra_bytes"] = max(stats["peak_extra_bytes"] or 0, extra)
    return [answers[i] for i in range(len(queries))]


@torch.inference_mode()
def benchmark(engine, vocab, pairs, model, *, rounds=3):
    """Measure four frozen pairs. No text, individual forecasts or tensors are returned."""
    if (
        not isinstance(pairs, np.ndarray)
        or pairs.shape != (4, 2, 4, 128)
        or pairs.dtype.kind not in "iu"
        or pairs.min() < 0
        or type(rounds) is not int
        or rounds < 1
        or any(model[k]["chosen"] not in gate.CONDITIONAL for k in ROUTED.values())
    ):
        raise ValueError("Expected four valid pairs, two fitted gates and positive rounds")
    if not engine.restored():
        raise RuntimeError("Expected unchanged model at entry")
    rng = np.random.default_rng(SEED)
    setup = []
    methods = {
        name: dict(
            round_ns=[0] * rounds,
            samples=[],
            peak_extra_bytes=None,
            calls=0,
            probes=0,
            correct=0,
            nll_sum=0.0,
        )
        for name in MODES
    }
    checks = {
        k: dict(decision_disagreements=0, winner_disagreements=0, max_abs_loss=0.0)
        for k in (*ROUTED, "repeats")
    }
    checks["write"] = dict(winner_disagreements=0, max_abs_loss=0.0)
    # A schedule and its reverse give every method the same mean position.
    rotated = MODES[2:] + MODES[:2]
    orders = (MODES, MODES[::-1], rotated, rotated[::-1])
    for pair, order in zip(pairs, orders, strict=True):
        support, requests, _ = path.anonymize(pair, rng)
        engine.pace()
        tool, costs = _clocked_enroll(engine, vocab, support)
        setup.append(costs)
        answers = {}
        for name in order:
            engine.pace()
            with _write(engine, tool, costs) if name == "write" else nullcontext():
                answers[name] = _timed(
                    engine, vocab, tool, model, name, requests, methods[name], checks["repeats"]
                )
        engine.pace()
        _check_pair(engine, vocab, tool, model, requests, answers, checks)
        del tool, answers
    if not engine.restored():
        raise RuntimeError("Model changed during timing")
    for stats in methods.values():
        stats["p50_ns"] = float(median(stats.pop("samples")))
    return dict(
        device=str(engine.dev),
        torch=str(torch.__version__),
        seed=SEED,
        pairs=len(pairs),
        rounds=rounds,
        warmups_per_method_per_pair=1,
        requests=16,
        targets=16 * path.SCORED,
        setup=setup,
        methods=methods,
        checks=checks,
    )
