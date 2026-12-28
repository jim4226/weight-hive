"""A fresh window of two existing, pinned document collections. No model scoring."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import capture, plan, tasks
from .fetch import ROOT

SOURCE = ("manuals", "articles")
OFF = 1536
WIDTH = 128
POSITIONS = tuple(range(37, 128, 6))
N = 32
LOCK = plan.PUBLIC / "plain-sources.json"
LOCAL = ROOT / "plain" / "passages.npy"


def digest(row):
    return sha256(np.asarray(row, dtype="<i8").tobytes()).hexdigest()


def stream(tokenizer):
    from dose.source import _ids, manuals, prose

    for text in manuals._manuals(manuals.PATH):
        for span in manuals._spans(text):
            x = _ids(tokenizer, span)
            if len(x) >= 512:
                yield "manuals", x[:OFF], x[OFF : OFF + WIDTH]
                break
    docs = list(prose._articles(prose._rows(prose.PATH)))
    titles = Counter(k for k, _ in docs)
    for title, body in docs:
        x = _ids(tokenizer, body)
        if len(x) < 512:
            continue
        t = x[OFF : OFF + WIDTH]
        if (
            not title
            or titles[title] != 1
            or (len(t) == WIDTH and manuals._STOP.search(tokenizer.decode(t.tolist())))
        ):
            t = t[:0]
        yield "articles", x[:OFF], t


def eligible(pairs):
    from dose.source import _windows

    seen, blocked, rows = {}, set(), []
    for name, guard, tail in pairs:
        for k in _windows(guard):
            previous = seen.get(k, -1)
            if previous >= 0:
                blocked.add(previous)
            seen[k] = -1
        if len(tail) != WIDTH:
            continue
        i = len(rows)
        rows.append((name, tail.copy()))
        for k in _windows(tail):
            if k in seen:
                blocked.add(i)
                if seen[k] >= 0:
                    blocked.add(seen[k])
            else:
                seen[k] = i
    return [(name, x) for i, (name, x) in enumerate(rows) if i not in blocked]


def data(assets, fetch):
    from hive.intent_data import MODEL_DIR, MODEL_FILES
    from dose.source import manuals, prose
    from transformers import AutoTokenizer

    if fetch:
        for source in (manuals, prose):
            source.prepare()
    directory = assets / MODEL_DIR
    for p, expected in MODEL_FILES.items():
        if capture.sha(directory / p) != expected:
            raise ValueError("Wrong pinned model")
    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False
    )
    clean = eligible(stream(tokenizer))
    selected, counts = [], {}
    for name in SOURCE:
        rows = sorted((x for s, x in clean if s == name), key=digest)
        counts[name] = len(rows)
        if len(rows) < N:
            raise ValueError("Not enough documents")
        selected += rows[:N]
    return np.stack(selected), counts


def sources(rows, counts):
    from dose.source import manuals, prose
    from hive.intent_data import REVISION

    files = (
        "prospect/plain.md",
        "prospect/plain_sources.py",
        "articles/source.py",
        "shelf/source.py",
        "dose/source.py",
        "hive/intent_data.py",
    )
    return dict(
        sources=SOURCE,
        eligible=counts,
        documents=N,
        offset=OFF,
        length=WIDTH,
        targets=POSITIONS,
        revision=REVISION,
        passagedigests=[digest(x) for x in rows],
        archives=[manuals.ARCHIVE_SHA, prose.ARCHIVE_SHA],
        files={p: capture.sha(Path(p)) for p in files},
    )


def load():
    import json

    rows = np.load(LOCAL, allow_pickle=False)
    expected = LOCK.read_bytes()
    if rows.shape != (len(SOURCE) * N, WIDTH) or rows.dtype.kind != "i" or (rows < 0).any():
        raise ValueError("Malformed text sample")
    if tasks.serialize(sources(rows, json.loads(expected)["eligible"])) != expected:
        raise ValueError("Document selection drift")
    return rows


def main():
    import pyarrow

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--register", action="store_true")
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--assets", type=Path, default=Path("assets"))
    a = p.parse_args()
    rows, counts = data(a.assets, a.fetch)
    spec = tasks.serialize(sources(rows, counts))
    if a.register:
        with LOCK.open("xb") as f:
            f.write(spec)
    if spec != LOCK.read_bytes():
        raise ValueError("Selection does not match recorded documents")
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    if not LOCAL.exists():
        with LOCAL.open("xb") as f:
            np.save(f, rows, allow_pickle=False)
    load()
    print(
        "Passages",
        len(rows),
        counts,
        "targets",
        len(rows) * len(POSITIONS),
        "pyarrow",
        pyarrow.__version__,
    )


if __name__ == "__main__":
    main()
