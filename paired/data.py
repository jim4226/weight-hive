"""Two independently posed field queries per fresh dialogue, with exact span answers.

This preparation step alone reads source annotations. Use load("inputs") for
forecasting and load("grade") only after the predictions are sealed.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from fieldtest import data as old

CACHE = Path("cache/whpairs")
MANIFEST = Path("paired/inputs.json")
SEED = "wh-paired-1"
LIMIT, QUOTA = 12, 16
PRIOR = "1aef08f628e3bd9ad6c1c9af3f30655f2cf5d3c5409af153ad59307e20cb110b"
ADDED = ("Alarm", "Calendar", "Homes")


def exclusions(blob, tokenizer):
    """Reselect the old cohort and authenticate all three banks without opening them."""
    if old.check() != PRIOR:
        raise ValueError("Different original field study")
    meta = old.metadata()
    bank, _ = old.candidates(blob, old.encoder(tokenizer))
    selected, counts = old.select(bank)
    if sorted(selected) != meta["domains"] or counts != meta["available"]:
        raise ValueError("Changed original domain pools")
    groups = [selected[d] for d in meta["domains"]]
    rebuilt = {
        "inputs": [
            [{"text": r.text, "field": r.field, "alternate": r.alternate} for r in g]
            for g in groups
        ],
        "practice": [[r.token for r in g[:48]] for g in groups],
        "grade": [[r.token for r in g[48:]] for g in groups],
    }
    if {k: sha256(old.encode(v)).hexdigest() for k, v in rebuilt.items()} != meta["files"]:
        raise ValueError("Could not reproduce original inputs and targets")
    used = {r.dialogue for g in groups for r in g}
    texts = {old.normalized(r.text) for g in groups for r in g}
    if len(used) != 1280 or len(texts) != 1280:
        raise ValueError("Missing original exclusions")
    return used, texts


def encoder(path):
    from tokenizers import Tokenizer

    if sha256(path.read_bytes()).hexdigest() != old.TOKENIZER_SHA:
        raise ValueError("Changed Qwen tokenizer")
    tokenizer = Tokenizer.from_file(str(path))

    @cache
    def tokens(value):
        ids = tokenizer.encode(value, add_special_tokens=False).ids
        if tokenizer.decode(ids, skip_special_tokens=False) != value:
            raise ValueError("Answer does not round trip through the tokenizer")
        return tuple(ids)

    return tokens


@dataclass(frozen=True)
class Span:
    name: str
    start: int
    end: int
    field: str
    answer: str
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class Pair:
    dialogue: tuple[str, str]
    turn: int
    text: str
    slots: tuple[Span, Span]

    def priority(self, purpose):
        names = sorted(s.name for s in self.slots)
        return sha256(old.encode([SEED, purpose, *self.dialogue, self.turn, *names])).digest()

    def ordered(self):
        # Orientation is independent of selection and the original mention order.
        return self.slots[::-1] if self.priority("display")[0] % 2 else self.slots


def pairs(split, dialogue, descriptions, tokens, used, texts):
    key = (split, dialogue["dialogue_id"])
    if key in used:
        return
    for t, turn in enumerate(dialogue["turns"]):
        text = turn["utterance"]
        if turn["speaker"] != "USER" or len(text) < 13 or len(turn["frames"]) != 1:
            continue
        frame = turn["frames"][0]
        service, items = frame["service"], frame["slots"]
        if len(items) < 2 or old.normalized(text) in texts:
            continue
        freq = Counter(item["slot"] for item in items)
        valid = []
        for item in sorted(items, key=lambda r: r["slot"]):
            name = item["slot"]
            start, end = item["start"], item["exclusive_end"]
            if freq[name] != 1 or not 0 <= start < end <= len(text):
                continue
            answer = text[start:end]
            ids = tokens(answer)
            if 1 <= len(ids) <= LIMIT and old.normalized(answer):
                valid.append(Span(name, start, end, descriptions[service, name], answer, ids))
        for a, b in combinations(valid, 2):
            if a.field == b.field or max(a.start, b.start) < min(a.end, b.end):
                continue
            left, right = old.normalized(a.answer), old.normalized(b.answer)
            if left not in right and right not in left:
                yield service.rsplit("_", 1)[0], Pair(key, t, text, (a, b))


def candidates(blob, tokens, used, texts):
    schemas = {
        path.split("/")[0]: {
            (s["service_name"], r["name"]): r["description"] for s in services for r in s["slots"]
        }
        for path, services in old.documents(blob, r"(?:train|dev|test)/schema\.json")
    }
    bank = {name.rsplit("_", 1)[0]: [] for fields in schemas.values() for name, _ in fields}
    for path, rows in old.documents(blob, r"(?:train|dev|test)/dialogues_\d+\.json"):
        split = path.split("/")[0]
        for dialogue in rows:
            for domain, pair in pairs(split, dialogue, schemas[split], tokens, used, texts):
                bank[domain].append(pair)
    return bank


def domains():
    return sorted((set(old.metadata()["domains"]) - {"Travel"}) | set(ADDED))


def prepare(blob, tokenizer):
    used, texts = exclusions(blob, tokenizer)
    bank = candidates(blob, encoder(tokenizer), used, texts)
    # fieldtest.select delegates both hash priorities to Pair, using the new seed.
    selected, available = old.select(bank, QUOTA)
    names = sorted(selected)
    if names != domains() or len(names) != 18:
        raise ValueError("Changed domain eligibility")
    groups = [selected[d] for d in names]
    rows = [p for group in groups for p in group]
    chosen = {p.dialogue for p in rows}
    normalized = {old.normalized(p.text) for p in rows}
    if len(chosen) != 288 or len(normalized) != 288 or chosen & used or normalized & texts:
        raise ValueError("Dialogue or normalized utterance reused")

    files = {
        "inputs": old.encode(
            [[[{"text": p.text, "field": s.field} for s in p.ordered()] for p in g] for g in groups]
        ),
        "grade": old.encode([[[s.answer for s in p.ordered()] for p in g] for g in groups]),
    }
    lengths = Counter(len(s.tokens) for p in rows for s in p.slots)
    manifest = {
        "fieldtest": PRIOR,
        "archive_sha256": old.ARCHIVE_SHA,
        "tokenizer_sha256": old.TOKENIZER_SHA,
        "seed": SEED,
        "domains": names,
        "allocation": list(selected),
        "available": available,
        "excluded_dialogues": len(used),
        "excluded_utterances": len(texts),
        "pairs_per_domain": QUOTA,
        "pairs": len(rows),
        "by_split": {s: sum(p.dialogue[0] == s for p in rows) for s in old.SPLITS},
        "target_tokens": {str(i): lengths[i] for i in range(1, LIMIT + 1)},
        "both_multitoken": sum(all(len(s.tokens) > 1 for s in p.slots) for p in rows),
        "both_single_token": sum(all(len(s.tokens) == 1 for s in p.slots) for p in rows),
        "same_first_token": sum(p.slots[0].tokens[0] == p.slots[1].tokens[0] for p in rows),
        "files": {k: sha256(v).hexdigest() for k, v in files.items()},
    }
    return old.encode(manifest), files


def metadata():
    raw = MANIFEST.read_bytes()
    record = json.loads(raw)
    if (
        old.encode(record) != raw
        or record["seed"] != SEED
        or not record["fieldtest"] == old.check() == PRIOR
        or record["tokenizer_sha256"] != old.TOKENIZER_SHA
        or record["archive_sha256"] != old.ARCHIVE_SHA
        or record["domains"] != domains()
        or record["pairs_per_domain"] != QUOTA
        or record["pairs"] != 288
        or sum(record["target_tokens"].values()) != 576
        or set(record["files"]) != {"inputs", "grade"}
        or any(not re.fullmatch("[0-9a-f]{64}", h) for h in record["files"].values())
    ):
        raise ValueError("Changed paired cohort")
    return record


def check():
    return sha256(old.encode(metadata())).hexdigest()


def load(name):
    if name not in ("inputs", "grade"):
        raise ValueError("Unknown paired file")
    expected = metadata()["files"][name]
    raw = (CACHE / (name + ".json")).read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError("Changed paired " + name)
    return json.loads(raw)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("prepare", "verify"))
    cli.add_argument("--tokenizer", type=Path, default=old.TOKENIZER)
    args = cli.parse_args()
    report, files = prepare(old.archive(download=False), args.tokenizer)
    if MANIFEST.exists() and MANIFEST.read_bytes() != report:
        raise ValueError("Reconstructed sample differs from paired manifest")
    if args.stage == "prepare":
        for name, data in files.items():
            old.write_once(CACHE / (name + ".json"), data)
        old.write_once(MANIFEST, report)
    if MANIFEST.read_bytes() != report:
        raise ValueError("Expected registered sample")
    print("Verified 288 distinct dialogues and 576 targets.", check())


if __name__ == "__main__":
    main()
