"""Curate binary tasks. This is the only step allowed to see labels before prediction.

Screen task structure and balance examples. The learner consumes the resulting
prompts and only the practice portion of the answer key.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import re
import unicodedata

from . import fetch

FOLDER = fetch.ROOT / "split"
MANIFEST = fetch.META
SIZE = (16, 16, 16, 48)
DEV = 5
MERGE = {
    "e_snli": "snli",
    "scitailv1.1": "scitail",
    "defeasible_nli_atomic": "atomic",
    "amazon_fine_food_reviews": "amazon_polarity",
    "adversarial_qa": "squad2.0",
}
SEED = "wh-transfer-121"
OPEN = ("CC BY", "CC0", "MIT", "BSD", "Apache 2.0", "GPL")


def serialize(x):
    return (
        json.dumps(
            x, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf8")
        + b"\n"
    )


def hashed(x):
    return sha256(serialize(x)).hexdigest()


def pick(*args):
    return hashed((SEED, *args))


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).strip("'.!?\"")


def words(text):
    return tuple(re.findall(r"\w+", normalize(text), flags=re.UNICODE))


def okay(s, limit):
    return 0 < len(s) <= limit and "<|" not in s and "|>" not in s and "\x00" not in s


class Dedup:
    """Reject equal word sequences and high five-word shingle overlap."""

    def __init__(self):
        self.exact = set()
        self.counts = []
        self.by = defaultdict(list)

    def admit(self, s):
        w = words(s)
        if not w or w in self.exact:
            return False
        hashes = {w[i : i + 5] for i in range(len(w) - 4)}
        common = Counter(j for g in hashes for j in self.by.get(g, ()))
        if any(5 * n >= 4 * (len(hashes) + self.counts[j] - n) for j, n in common.items()):
            return False
        self.exact.add(w)
        for g in hashes:
            self.by[g].append(len(self.counts))
        self.counts.append(len(hashes))
        return True


def read(name, blob):
    raw = (fetch.FOLDER / (name + ".json")).read_bytes()
    if fetch.blob_id(raw) != blob:
        raise ValueError("Content changed for " + name)
    return json.loads(raw)


def metadata(d, name, blob):
    terms = d.get("Instance License", [])
    source = d.get("Source", [])
    if (
        len(terms) != 1
        or not terms[0].startswith(OPEN)
        or "-ND" in terms[0]
        or len(source) != 1
        or len(d["Definition"]) != 1
        or not okay(d["Definition"][0], 750)
    ):
        return None
    src = source[0].lower().strip()
    group = MERGE.get(src, src)
    options = Counter(normalize(o) for row in d["Instances"] for o in row["output"])
    if (
        len(options) != 2
        or min(options.values()) < sum(SIZE) // 2
        or any(not okay(v, 64) for v in options)
    ):
        return None
    return dict(
        name=name, blob=blob, source=src, group=group, terms=terms[0], category=d["Categories"][0]
    )


def choose(d, name):
    """Treat the two answers as a task specification. Their displayed order is a random bit per task."""
    counts = defaultdict(Counter)
    pool = defaultdict(list)
    for r in d["Instances"]:
        if len(r["output"]) != 1 or not okay(r["input"], 820):
            continue
        v = r["output"][0]
        k = normalize(v)
        counts[k][v] += 1
        pool[k].append((r["id"], r["input"]))
    if len(counts) != 2:
        return None
    labels = sorted(counts, key=lambda answer: pick("order", name, answer))
    options = [counts[k].most_common(1)[0][0].strip() for k in labels]
    if not all(okay(s, 80) for s in options):
        return None
    for k in labels:
        pool[k].sort(key=lambda item: pick("input", name, item[0]))
    return (options, [pool[k] for k in labels])


def sample(d, name, prior):
    selected = choose(d, name)
    if not selected:
        return None
    options, pool = selected
    total = sum(SIZE) // 2
    check = Dedup()
    for text in prior:
        if not check.admit(text):
            raise ValueError("Duplicate in previously accepted inputs")
    for row in d.get("Positive Examples", []) + d.get("Negative Examples", []):
        if row.get("input"):
            check.admit(row["input"])
    buckets = [[], []]
    # Interleave the two sides so a near duplicate never settles two questions.
    for i in range(max(map(len, pool))):
        for y in (0, 1):
            if i < len(pool[y]) and len(buckets[y]) < total:
                uid, text = pool[y][i]
                if check.admit(text):
                    buckets[y].append((uid, text, y))
        if min(map(len, buckets)) == total:
            break
    if min(map(len, buckets)) < total:
        return None
    rows = []
    for amount in SIZE:
        pair = []
        for b in buckets:
            pair.extend(b[: amount // 2])
            del b[: amount // 2]
        rows.extend(sorted(pair, key=lambda r: pick("shuffle", name, r[0])))
    unit = dict(instruction=d["Definition"][0].strip(), options=options, text=[q[1] for q in rows])
    return unit, [r[2] for r in rows]


def screen():
    if (
        sha256((fetch.ROOT / "ni.md").read_bytes()).hexdigest()
        != "6fd323d26079656a671e2903fe290204000bc65890c41b29d2f88c205479c8d6"
    ):
        raise ValueError("Catalog changed")
    group = defaultdict(list)
    start = fetch.candidates()
    for name, blob in start.items():
        d = read(name, blob)
        info = metadata(d, name, blob)
        if info:
            group[info["group"]].append(info)
    print(
        "catalog",
        len(start),
        "eligible before deduplication",
        sum(map(len, group.values())),
        "families",
        len(group),
    )
    return [
        sorted(v, key=lambda row: pick("task", row["name"]))
        for _, v in sorted(group.items(), key=lambda x: pick("family", x[0]))
    ]


def build(sets):
    tasks, inputs, practice, exam, accepted = [], [], [], [], []
    for group in sets:
        for item in group:
            d = read(item["name"], item["blob"])
            if metadata(d, item["name"], item["blob"]) != item:
                raise ValueError("Changed task")
            out = sample(d, item["name"], accepted)
            if out is None:
                continue
            unit, labels = out
            tasks.append(item)
            inputs.append(unit)
            practice.append(labels[: -SIZE[-1]])
            exam.append(labels[-SIZE[-1] :])
            accepted.extend(unit["text"])
            break
    if len(set(row["group"] for row in tasks)) != len(tasks):
        raise ValueError("Multiple tasks in one group")
    files = {"inputs": inputs, "practice": practice, "exam": exam}
    manifest = dict(
        revision=fetch.REV,
        tasks=tasks,
        sizes=SIZE,
        dev=DEV,
        hashes={k: hashed(v) for k, v in files.items()},
    )
    return manifest, files


def load(name):
    if name not in ("inputs", "practice"):
        raise ValueError("Only inputs and practice labels are available during fitting")
    raw = (FOLDER / (name + ".json")).read_bytes()
    metadata = json.loads(MANIFEST.read_bytes())
    if sha256(raw).hexdigest() != metadata["hashes"][name]:
        raise ValueError("Input digest changed")
    return json.loads(raw)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--catalog", action="store_true", help="Build the complete manifest from scratch"
    )
    args = p.parse_args()
    if args.catalog:
        sets = screen()
    else:
        sets = [[t] for t in json.loads(MANIFEST.read_bytes())["tasks"]]
    manifest, files = build(sets)
    FOLDER.mkdir(parents=True, exist_ok=True)
    if args.catalog:
        dest = FOLDER / "tasks.json"
        if not dest.exists():
            dest.write_bytes(serialize(manifest))
    else:
        dest = MANIFEST
    if dest.read_bytes() != serialize(manifest):
        raise ValueError("Unexpected split")
    for name, payload in files.items():
        target = FOLDER / (name + ".json")
        if target.exists():
            if target.read_bytes() != serialize(payload):
                raise ValueError("Refusing to overwrite " + str(target))
        else:
            with target.open("xb") as f:
                f.write(serialize(payload))
    print(
        "tasks", len(manifest["tasks"]), "pilot", DEV, "sizes", SIZE, "manifest", hashed(manifest)
    )


if __name__ == "__main__":
    main()
