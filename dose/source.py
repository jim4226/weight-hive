"""Continue beyond the 512-token horizon of the earlier studies."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256

import numpy as np

from articles import source as prose
from shelf import source as manuals

LENGTH = 512
SEED = 90211
WINDOW = 64


def _ids(tokenizer, text):
    encoded = np.asarray(tokenizer.encode(text, add_special_tokens=False))
    if encoded.ndim != 1 or (
        encoded.size and (encoded.dtype.kind not in "iu" or encoded.min() < 0)
    ):
        raise ValueError("Expected nonnegative token IDs")
    return encoded.astype("<i8", copy=False)


def _passages(tokenizer):
    # Include *all* previous candidate openings as duplicate guards, even when
    # a candidate never reached evaluation in the previous experiment.
    for text in manuals._manuals(manuals.PATH):
        for span in manuals._spans(text):
            x = _ids(tokenizer, span)
            if len(x) >= LENGTH:
                yield "manuals", x[:LENGTH], x[LENGTH : 2 * LENGTH]
                break
    docs = list(prose._articles(prose._rows(prose.PATH)))
    counts = Counter(k for k, _ in docs)
    for key, body in docs:
        x = _ids(tokenizer, body)
        if len(x) < LENGTH:
            continue
        tail = x[LENGTH : 2 * LENGTH]
        if (
            not key
            or counts[key] != 1
            or (len(tail) == LENGTH and manuals._STOP.search(tokenizer.decode(tail.tolist())))
        ):
            tail = tail[:0]
        yield "articles", x[:LENGTH], tail


def _windows(x):
    for words in np.lib.stride_tricks.sliding_window_view(x, WINDOW):
        yield sha256(words).digest()


def _exclude(candidates):
    seen = {}
    blocked = set()
    saved = []
    for name, opening, tail in candidates:
        if len(opening) != LENGTH:
            raise ValueError("Expected an earlier opening")
        for key in _windows(opening):
            other = seen.get(key, -1)
            if other >= 0:
                blocked.add(other)
            seen[key] = -1
        if len(tail) != LENGTH:
            continue
        n = len(saved)
        saved.append((name, tail.copy()))
        for key in _windows(tail):
            if key in seen:
                blocked.add(n)
                if seen[key] >= 0:
                    blocked.add(seen[key])
            else:
                seen[key] = n
    return [(name, ids) for i, (name, ids) in enumerate(saved) if i not in blocked]


def select(tokenizer, per_domain):
    if type(per_domain) is not int or per_domain < 1:
        raise ValueError("Positive number of complete groups required")
    rows = _exclude(_passages(tokenizer))
    groups = {}
    counts = {}
    for i, name in enumerate(("manuals", "articles")):
        pool = [x for domain, x in rows if domain == name]
        counts[name] = len(pool)
        if len(pool) < per_domain * 6:
            raise ValueError(f"Too few {name}")
        order = np.random.default_rng(SEED + i).permutation(len(pool))[: per_domain * 6]
        groups[name] = np.stack([pool[j] for j in order]).reshape(per_domain, 6, 4, 128)
    return groups, counts
