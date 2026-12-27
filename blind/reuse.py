"""Pair raw text replay with reuse of Qwen's 256-token attention state."""

from __future__ import annotations

from statistics import median
from types import SimpleNamespace

import numpy as np
import torch

from articles import adapt, features
from . import engine as path, gate, live, signals


MODES = ("text", "cached_text", "blind_text", "cached_blind_text")
REFERENCES = {"cached_text": "text", "cached_blind_text": "blind_text"}


class Enrollment:
    """A contiguous copy of the enrollment keys and values. No request updates it."""

    def __init__(self, past):
        if hasattr(past, "to_legacy_cache"):
            # Transformers 4.51 Qwen2 accepts a Cache, not bare key/value pairs.
            self.restore = type(past).from_legacy_cache
            past = past.to_legacy_cache()
        else:
            self.restore = tuple  # A legacy core that produced a tuple consumes one.
        if not isinstance(past, (list, tuple)) or not past:
            raise ValueError("Missing enrollment state")
        if any(not isinstance(layer, (list, tuple)) or len(layer) != 2 for layer in past):
            raise ValueError("Expected one key and value per layer")
        tensors = [t for layer in past for t in layer]
        if any(not torch.is_tensor(t) or t.ndim != 4 or t.shape[0] != 1 or t.shape[-2] != 256
               or not t.numel() or t.shape != tensors[0].shape or t.dtype != tensors[0].dtype
               or t.device != tensors[0].device for t in tensors):
            raise ValueError("Expected matching batch-one Qwen states for 256 positions")
        self.data = torch.stack(tensors)

    def branch(self):
        # One timed device copy. Both in-place writes and cache growth are private.
        parts = self.data.clone().unbind()
        return self.restore(tuple(zip(parts[::2], parts[1::2], strict=True)))

    def check(self, snapshot):
        if not torch.equal(self.data.view(torch.uint8), snapshot):
            raise RuntimeError("Enrollment attention state changed")


def _prepare(engine, support, device):
    start = live._clock(device)
    ids = path.tokens(support, device, 128)
    text = ids.reshape(1, 256)
    store_ns = live._clock(device) - start
    # The similarity profile uses two independent blocks, as in path.enroll.
    # The reusable attention state must instead see one consecutive sequence.
    start = live._clock(device)
    r, _ = features.extract(engine.core, ids, keys=False)
    profile = signals.prepare(support.reshape(-1), r.flatten(0, 1).cpu().numpy())
    profile_ns = live._clock(device) - start
    start = live._clock(device)
    _, _, past = live._cached(engine.core, text, False)
    history = Enrollment(past)
    cache_ns = live._clock(device) - start
    setup = dict(store_text_ns=store_ns, profile_ns=profile_ns, cache_ns=cache_ns,
                 text_bytes=text.numel() * text.element_size(),
                 profile_bytes=signals.state_bytes(profile),
                 cache_bytes=history.data.numel() * history.data.element_size())
    return SimpleNamespace(enrollment=text, profile=profile), history, setup


def _route(engine, vocab, tool, rule, history, prefix):
    """The suffix is absent. Save the selected branch's last state and private KV."""
    if prefix.shape != (1, path.VISIBLE):
        raise ValueError("Expected a single detached 32-token prefix")
    name = rule["chosen"]
    if name not in ("probe", "full") or (
        name == "probe" and isinstance(rule["thresholds"]["probe"], str)
    ):
        return live._route(engine, vocab, tool, rule, "text", prefix)
    ids = path.tokens(prefix, engine.dev, path.VISIBLE)
    plain, _, short = live._cached(engine.core, ids, False)
    if name == "full":
        common = path.similarities(tool, prefix, plain)
    replay, _, long = live._cached(engine.core, ids, False, history.branch())
    gain = path.prefix_advantage(vocab, ids, plain, replay)
    if name == "full":
        call = bool(gate._positive(rule[name], np.column_stack((common, gain)))[0])
    else:
        call = bool(gate._calls(gain, rule["thresholds"]["probe"])[0])
    last, kv = (replay, long) if call else (plain, short)
    return call, True, (last[:, -1:], None, kv)


def _request(engine, vocab, tool, model, history, mode, query):
    if mode in ("text", "blind_text"):
        return live._request(engine, vocab, tool, model, mode, query)
    call, probe, cache = True, False, None
    if mode == "cached_blind_text":
        call, probe, cache = _route(engine, vocab, tool, model["text"], history,
                                    query[:, :path.VISIBLE].copy())
    elif mode != "cached_text":
        raise ValueError("Unknown text path")
    if cache is None:
        # A static path or a gate which did not retain a matching prefix.
        ids = path.tokens(query, engine.dev, 128)
        targets = vocab.indices(ids[:, path.VISIBLE:])
        if call:
            r, _, _ = live._cached(engine.core, ids[:, :-1], False, history.branch())
        else:
            r, _ = features.extract(engine.core, ids[:, :-1], keys=False)
        r = r[:, -path.SCORED:]
    else:
        # Position 31 forecasts token 32. Only 95 further inputs are needed.
        last, _, kv = cache
        suffix = path.tokens(query[:, path.VISIBLE:], engine.dev, path.SCORED)
        targets = vocab.indices(suffix)
        r, _, _ = live._cached(engine.core, suffix[:, :-1], False, kv)
        r = torch.cat((last, r), dim=1)
    loss, top = adapt.measures(r, targets, vocab)
    return dict(call=call, probe=probe, correct=int((top == targets).sum()),
                loss=loss.cpu().numpy(), top=top.cpu().numpy())


def _compare(check, answer, baseline):
    check["requests"] += 1
    check["decision_disagreements"] += int(answer["call"] != baseline["call"])
    check["probe_disagreements"] += int(answer["probe"] != baseline["probe"])
    live._compare(check, answer, baseline)


def _time_mode(engine, vocab, tool, model, history, snapshot, mode, queries, stats, repeats):
    device = torch.device(engine.dev)
    _request(engine, vocab, tool, model, history, mode, queries[:1])
    history.check(snapshot)
    engine.pace()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        base = torch.cuda.memory_allocated(device)
    answers = []
    for rep in range(len(stats["round_ns"])):
        for offset in range(4):
            i = (offset + rep) % 4
            query = queries[i:i + 1]
            start = live._clock(device)
            result = _request(engine, vocab, tool, model, history, mode, query)
            elapsed = live._clock(device) - start
            stats["round_ns"][rep] += elapsed
            stats["samples"].append(elapsed)
            if rep:
                _compare(repeats, result, answers[i])
            else:
                answers.append(result)
                stats["calls"] += int(result["call"])
                stats["probes"] += int(result["probe"])
                stats["correct"] += result["correct"]
                stats["nll_sum"] += float(result["loss"].sum())
        history.check(snapshot)
        engine.pace()
    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated(device) - base
        stats["peak_extra_bytes"] = max(stats["peak_extra_bytes"] or 0, peak)
    return answers


@torch.inference_mode()
def benchmark(engine, vocab, pairs, model, *, rounds=3):
    """Use the first four blind evaluation pairs. Return aggregate measurements only."""
    if (not isinstance(pairs, np.ndarray) or pairs.shape != (4, 2, 4, 128)
            or pairs.dtype.kind not in "iu" or pairs.min() < 0
            or type(rounds) is not int or rounds < 1 or not isinstance(model, dict)
            or not isinstance(model.get("text"), dict)
            or model["text"].get("chosen") not in gate.CONDITIONAL):
        raise ValueError("Expected four valid pairs, a fitted text gate and positive rounds")
    if not engine.restored():
        raise RuntimeError("Expected unmodified model")
    rng = np.random.default_rng(live.SEED)
    setup = []
    methods = {k: dict(round_ns=[0] * rounds, samples=[], calls=0, probes=0, correct=0,
                       nll_sum=0.0, peak_extra_bytes=None) for k in MODES}
    checks = {k: dict(requests=0, decision_disagreements=0, probe_disagreements=0,
                      winner_disagreements=0, max_abs_loss=0.0) for k in (*REFERENCES, "repeats")}
    preview = dict(blind_text=0, cached_blind_text=0)
    rotated = MODES[2:] + MODES[:2]
    orders = (MODES, MODES[::-1], rotated, rotated[::-1])
    for pair, order in zip(pairs, orders, strict=True):
        support, queries, _ = path.anonymize(pair, rng)
        engine.pace()
        tool, history, cost = _prepare(engine, support, torch.device(engine.dev))
        snapshot = history.data.view(torch.uint8).clone()  # Untimed audit copy.
        answers = {}
        for name in order:
            engine.pace()
            answers[name] = _time_mode(engine, vocab, tool, model, history, snapshot, name,
                                       queries, methods[name], checks["repeats"])
        reference = path.preview(engine, vocab, tool, queries[:, :path.VISIBLE].copy(),
                                 policies=("text",))["text"]
        mask = gate.predict(model["text"], reference)["chosen"]
        for name in preview:
            preview[name] += sum(int(a["call"] != b) for a, b in zip(answers[name], mask, strict=True))
        for name, original in REFERENCES.items():
            for actual, expected in zip(answers[name], answers[original], strict=True):
                _compare(checks[name], actual, expected)
        history.check(snapshot)
        setup.append(dict(cost, cache_unchanged=True))
        del history, snapshot, tool, answers
    if not engine.restored():
        raise RuntimeError("Model changed during replay")
    for entry in methods.values():
        entry["p50_ns"] = float(median(entry.pop("samples")))
    # Average incremental setup cost divided by average per-request saving.
    expense = sum(row["cache_ns"] for row in setup) * 4 * rounds
    for name, original in REFERENCES.items():
        saving = sum(methods[original]["round_ns"]) - sum(methods[name]["round_ns"])
        methods[name]["break_even_requests"] = (expense + saving - 1) // saving if saving > 0 else None
    return dict(device=torch.device(engine.dev).type, torch=str(torch.__version__), seed=live.SEED,
                pairs=4, rounds=rounds, requests=16, targets=1536, warmups_per_method_per_pair=1,
                setup=setup, methods=methods, checks=checks, preview_disagreements=preview)
