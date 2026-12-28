"""A disjoint sample that failed the old two-vote criterion."""

import io
from collections import Counter, defaultdict
from hashlib import sha256

from perspective import data as d


def eligible(texts, votes):
    keys = {source: d.normalized(t) for source, t in texts.items()}
    copies = Counter(keys.values())
    distinct = {
        s: [(r, y) for r, y in ratings.items() if y is not None]
        for s, ratings in votes.items()
        if copies[keys[s]] == 1
    }
    kept = {k: v for k, v in distinct.items() if len(v) > 1}
    while True:
        counts = Counter(r for group in kept.values() for r, y in group)
        if min(counts.values()) >= 200:
            break
        kept = {k: [(r, y) for r, y in v if counts[r] >= 200] for k, v in kept.items()}
        kept = {k: v for k, v in kept.items() if len(v) > 1}
    who = {r: i for i, r in enumerate(sorted(counts))}
    alone = {
        s: (who[row[0][0]], row[0][1])
        for s, row in distinct.items()
        if len(row) == 1 and row[0][0] in who
    }
    return kept, who, alone


def select():
    texts, votes = {}, defaultdict(dict)
    for name in d.FILES:
        with (d.ROOT / name).open("rb") as src:
            raw = d.verified(src, name)
        with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8", newline="") as stream:
            d.read_csv(stream, texts, votes)
    old, who, kept = eligible(texts, votes)
    count, parts = d.partition(texts, votes)
    expected = {x.key: x.votes for split in parts.values() for x in split}

    def key(s):
        return sha256(("wh-perspective-1:" + s).encode("utf-8")).hexdigest()

    restored = {key(s): tuple(sorted((who[r], y) for r, y in votes)) for s, votes in old.items()}
    if restored != expected or count != len(who) or count != 67:
        raise ValueError("The original reader order was lost")
    used = {d.normalized(item.text) for split in parts.values() for item in split}
    new = [d.Item(texts[s], key(s), (value,)) for s, value in kept.items()]
    if any(d.normalized(x.text) in used or x.key in expected for x in new):
        raise ValueError("Earlier comment found")
    if len(new) != 4952 or len({x.votes[0][0] for x in new}) != 62:
        raise ValueError("New cohort differs")
    return sorted(new, key=lambda item: item.key)
