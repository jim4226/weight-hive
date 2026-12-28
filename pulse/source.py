"""Fourth windows from the two public sources. Prior windows are duplicate guards."""

from __future__ import annotations

from collections import Counter
import numpy as np

from dose.source import _ids, manuals, prose
from veto.source import clean

SEED = 90411
START = 1536
WIDTH = 512


def passages(tokenizer):
    for text in manuals._manuals(manuals.PATH):
        for span in manuals._spans(text):
            x = _ids(tokenizer, span)
            if len(x) >= 512:
                yield "manuals", x[:START], x[START : START + WIDTH]
                break
    docs = list(prose._articles(prose._rows(prose.PATH)))
    counts = Counter(k for k, _ in docs)
    for key, body in docs:
        x = _ids(tokenizer, body)
        if len(x) < 512:
            continue
        t = x[START : START + WIDTH]
        if (
            not key
            or counts[key] != 1
            or (len(t) == WIDTH and manuals._STOP.search(tokenizer.decode(t.tolist())))
        ):
            t = t[:0]
        yield "articles", x[:START], t


def select(tokenizer, n):
    if type(n) is not int or n < 1:
        raise ValueError("Positive number of groups")
    pairs = clean(passages(tokenizer))
    selected, counts = {}, {}
    for i, k in enumerate(("manuals", "articles")):
        pool = [x for name, x in pairs if name == k]
        counts[k] = len(pool)
        if len(pool) < n * 4:
            raise ValueError("Too few distinct files")
        rng = np.random.default_rng(SEED + i)
        chosen = rng.permutation(len(pool))[: n * 4]
        selected[k] = np.stack([pool[j] for j in chosen]).reshape(n, 4, 4, 128)
    return selected, counts
