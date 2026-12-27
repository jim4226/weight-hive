"""Compare four candidate histories on anonymous requests, without changing Qwen."""

from __future__ import annotations

import numpy as np
import torch

from articles import adapt, features
from blind import engine as single, gate


_BITS = (1, 2, 4, 8)
_COLUMNS = ("leave", *_BITS)
_REQUESTS, _BATCH = 12, 4


def _check_masks(routes, lexical):
    for raw, choices in ((routes, (0, *_BITS)), (lexical, _BITS)):
        bits = np.asarray(raw)
        if (
            bits.shape != (_REQUESTS,)
            or bits.dtype.kind not in "iu"
            or not np.isin(bits, choices).all()
        ):
            raise ValueError("Expected one valid text route per request")


def _residual(engine, ids, history=None):
    """Independent rows. Keep only the query positions of each causal forward."""
    packed = ids
    if history is not None:
        packed = torch.cat((history.expand(len(ids), -1), ids), dim=1)
    hidden, _ = features.extract(engine.core, packed, keys=False)
    return hidden[:, -ids.shape[1] :]


def _preview(engine, vocab, histories, prefixes, threshold):
    if prefixes.shape != (_REQUESTS, single.VISIBLE):
        raise ValueError("Expected twelve visible prefixes")
    gains = np.empty((_REQUESTS, len(_BITS)), dtype=np.float64)
    for start in range(0, _REQUESTS, _BATCH):
        batch = slice(start, start + _BATCH)
        ids = single.tokens(prefixes[batch], engine.dev, single.VISIBLE)
        base = _residual(engine, ids)
        for j, history in enumerate(histories):
            replay = _residual(engine, ids, history)
            gains[batch, j] = single.prefix_advantage(vocab, ids, base, replay)
        engine.pace()
    if not np.isfinite(gains).all():
        raise ArithmeticError("Invalid text preview")
    best = gains.argmax(axis=1)  # First enrolled manual wins an exact tie.
    use = gate._calls(gains[np.arange(_REQUESTS), best], threshold)
    bits = np.where(use, np.asarray(_BITS, dtype=np.int64)[best], 0)
    bits.flags.writeable = False
    return bits


def _metrics(engine, vocab, histories, queries):
    results = []
    for start in range(0, _REQUESTS, _BATCH):
        ids = single.tokens(queries[start : start + _BATCH], engine.dev, 128)
        targets = vocab.indices(ids[:, single.VISIBLE :])
        predictions = {}
        for column, history in zip(_COLUMNS, (None, *histories), strict=True):
            state = _residual(engine, ids, history)[:, single.TAIL]
            predictions[column] = adapt.measures(state, targets, vocab, max_tokens=192)
        summary = single.metrics(predictions, targets)
        results.append(np.stack([summary[k] for k in _COLUMNS], axis=1))
        engine.pace()
    return np.concatenate(results)


@torch.inference_mode()
def alternatives(engine, vocab, support, queries, routes, lexical, text_rule):
    """Freeze the preview before scoring. Return one common table for all text policies.

    Columns are leave, bit 1, bit 2, bit 4 and bit 8. Each cell contains summed
    loss, correct, repaired and spoiled. The caller indexes this table with the
    supplied activation and lexical choices, preview bits or evaluator-only IDs.
    """
    for raw, shape in ((support, (4, 2, 128)), (queries, (_REQUESTS, 128))):
        if not isinstance(raw, np.ndarray) or raw.shape != shape or raw.dtype != np.int64:
            raise ValueError("Unexpected manual token array")
    _check_masks(routes, lexical)
    if not isinstance(text_rule, dict) or text_rule.get("chosen") != "probe":
        raise ValueError("Expected the frozen probe rule for text")
    try:
        threshold = text_rule["thresholds"]["probe"]
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing text probe threshold") from exc
    gate._calls(np.zeros(1), threshold)  # Validate the frozen setting before any forwards.

    histories = single.tokens(support.reshape(4, 256), engine.dev, 256)
    prefixes = queries[:, : single.VISIBLE].copy()
    preview = _preview(engine, vocab, histories, prefixes, threshold)
    metrics = _metrics(engine, vocab, histories, queries)
    return {"preview": preview, "metrics": metrics}
