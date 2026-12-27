"""Build disjoint fixed-length streams from WikiText-2 raw training articles."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from unicodedata import normalize
from urllib.request import urlopen

import numpy as np

from forwarding.prose import SOURCE as VALIDATION_SOURCE

SOURCE = VALIDATION_SOURCE.replace("/validation-", "/train-")
PATH = Path("cache/articles/train.parquet")
ARCHIVE_SIZE = 6_357_543
ARCHIVE_SHA = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"
SEED = 290471
CALIBRATION = 64
EVALUATION = 384
BLOCKS = 4
WIDTH = 128
_HEADING = re.compile(r"(=+(?:\s+=+)*)\s+(.+?)\s+(=+(?:\s+=+)*)")


def _verified(stream) -> bytes:
    raw = stream.read(ARCHIVE_SIZE + 1)
    if len(raw) != ARCHIVE_SIZE or sha256(raw).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected WikiText-2 raw training archive")
    return raw


def prepare(path: Path = PATH) -> None:
    """Check an existing file or atomically install the verified training archive."""
    path = Path(path)
    if path.exists():
        with path.open("rb") as stream:
            _verified(stream)
        return
    with urlopen(SOURCE, timeout=90) as response:
        raw = _verified(response)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp.write(raw)
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(temp.name, path)


def _rows(path: Path):
    import pyarrow.parquet as pq

    with Path(path).open("rb") as stream:
        archive = BytesIO(_verified(stream))
    return pq.ParquetFile(archive).read(columns=["text"], use_threads=False)["text"].to_pylist()


def _articles(rows):
    """Use each top-level heading as a hard boundary, never as input text."""
    title = None
    paragraphs = []
    for row in rows:
        line = row.strip()
        if not line:
            continue
        if line.startswith("="):
            match = _HEADING.fullmatch(line)
            if not match or match[1].count("=") != match[3].count("="):
                raise ValueError("Malformed WikiText heading")
            if match[1] == "=":
                if title is not None:
                    yield title, "\n\n".join(paragraphs)
                key = normalize("NFKC", match[2]).casefold()
                title = re.sub(r"[\W_]+", " ", key).strip()
                paragraphs = []
        elif title is None:
            raise ValueError("Body before first article")
        else:
            paragraphs.append(line)
    if title is not None:
        yield title, "\n\n".join(paragraphs)


def _eligible(rows, tokenizer):
    articles = list(_articles(rows))
    titles = Counter(title for title, _ in articles)
    candidates = []
    excluded = set()
    seen = {}
    for title, body in articles:
        ids = tokenizer.encode(body, add_special_tokens=False)
        if len(ids) < BLOCKS * WIDTH:
            continue
        prefix = np.asarray(ids[: BLOCKS * WIDTH], dtype=np.int64)
        if prefix.shape != (BLOCKS * WIDTH,) or np.any(prefix < 0):
            raise ValueError("Expected a flat sequence of token indices")
        index = len(candidates)
        candidates.append(prefix.reshape(BLOCKS, WIDTH))
        if not title or titles[title] > 1:
            excluded.add(index)
        # Scan every offset, even across a block boundary. Drop both owners
        # of a duplicate, including a repeat within a single article.
        for window in np.lib.stride_tricks.sliding_window_view(prefix, WIDTH):
            digest = sha256(window).digest()
            if digest in seen:
                excluded.update((seen[digest], index))
            else:
                seen[digest] = index
    return [blocks for i, blocks in enumerate(candidates) if i not in excluded]


def select(tokenizer, path: Path = PATH) -> tuple[np.ndarray, np.ndarray, int]:
    """Verify the archive, then draw article-disjoint calibration and evaluation sets."""
    eligible = _eligible(_rows(path), tokenizer)
    count = CALIBRATION + EVALUATION
    if len(eligible) < count:
        raise ValueError(f"Need {count} distinct articles, found {len(eligible)}")
    indices = np.random.default_rng(SEED).choice(len(eligible), count, replace=False)
    calibration = np.stack([eligible[i] for i in indices[:CALIBRATION]])
    evaluation = np.stack([eligible[i] for i in indices[CALIBRATION:]])
    return calibration, evaluation, len(eligible)
