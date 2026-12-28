"""Build a local single-token slot-copy cohort from Google SGD and SGD-X v5.

Only preparation uses the original annotations. Training opens the prompt file
and practice keys independently. The held-out token file is only for grading.
"""

from __future__ import annotations

import argparse
import json
import re
import tarfile
import unicodedata
from collections import Counter
from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

CACHE = Path("cache/whdomains")
MANIFEST = Path("fieldtest/inputs.json")
TOKENIZER = Path("assets/Qwen2.5-1.5B-Instruct/tokenizer.json")
TOKENIZER_SHA = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
REV = "e852981ae34990f4358979625854259302feaa78"
REPO = "google-research-datasets/dstc8-schema-guided-dialogue"
URL = f"https://codeload.github.com/{REPO}/tar.gz/{REV}"
ARCHIVE_SHA = "ff97a9ab52b4cc9f25e1a093c96431512465e8377f9a1f57dc710a10484d2188"
SEED = "wh-fieldtest-1"
SPLITS = ("train", "dev", "test")
BLOCKS = {"fit": 16, "vote": 16, "audit": 16, "grade": 32}
EXCLUDED = ("Alarm", "Calendar", "Homes", "RideSharing")
FILES = ("inputs", "practice", "grade")


def encode(obj):
    return (
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\n"
    ).encode()


def write_once(path, blob):
    if path.exists():
        if path.read_bytes() != blob:
            raise ValueError("Different existing " + path.name)
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("xb") as out:
        out.write(blob)


def archive(download):
    path = CACHE / "public.tar.gz"
    if not path.exists() and download:
        with urlopen(URL, timeout=120) as response:
            blob = response.read(36_792_911 + 1)
    else:
        blob = path.read_bytes()
    if sha256(blob).hexdigest() != ARCHIVE_SHA:
        raise ValueError("SGD archive digest mismatch")
    if download and not path.exists():
        write_once(path, blob)
    return blob


def documents(blob, pattern):
    """Read only matching regular JSON members, without extracting any archive paths."""
    prefix = f"dstc8-schema-guided-dialogue-{REV}/"
    with tarfile.open(fileobj=BytesIO(blob), mode="r:gz") as source:
        for member in source:
            if member.isfile() and member.name.startswith(prefix):
                name = member.name[len(prefix) :]
                if re.fullmatch(pattern, name):
                    with source.extractfile(member) as f:
                        yield name, json.load(f)


def slot_map(original, variant):
    # Google's sgd_x/generate_sgdx_dialogues.py::create_schema_name_map
    # matches by position. Both the service and the slot names were renamed.
    descriptions = {}
    for old, new in zip(original, variant, strict=True):
        service = old["service_name"]
        if new["service_name"] != service + "5":
            raise ValueError("Mismatched SGD-X service")
        names = {}
        for a, b in zip(old["slots"], new["slots"], strict=True):
            if (
                a["name"] in names
                or b["name"] in names.values()
                or a["is_categorical"] != b["is_categorical"]
                or a["possible_values"] != b["possible_values"]
            ):
                raise ValueError("Mismatched SGD-X slot")
            names[a["name"]] = b["name"]
            descriptions[service, a["name"]] = a["description"], b["description"]
        for a, b in zip(old["intents"], new["intents"], strict=True):
            for part in ("required_slots", "optional_slots", "result_slots"):
                if {names[k] for k in a[part]} != set(b[part]):
                    raise ValueError("Mismatched SGD-X intent slots")
    return descriptions


def encoder(path):
    from tokenizers import Tokenizer

    if sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Qwen tokenizer digest mismatch")
    tokenizer = Tokenizer.from_file(str(path))

    @cache
    def token(value):
        ids = tokenizer.encode(value, add_special_tokens=False).ids
        if len(ids) != 1:
            return None
        if tokenizer.decode(ids, skip_special_tokens=False) != value:
            raise ValueError("Single token failed exact round trip")
        return ids[0]

    return token


def normalized(text):
    """Collapse punctuation and spacing in the case-folded NFKC word sequence."""
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


@dataclass(frozen=True)
class Example:
    dialogue: tuple[str, str]
    turn: int
    service: str
    slot: str
    text: str
    field: str
    alternate: str
    target: str
    token: int
    annotations: int

    def priority(self, purpose):
        # Neither the target token nor the two field descriptions enter either draw.
        return sha256(
            encode([SEED, purpose, self.dialogue, self.turn, self.service, self.slot])
        ).digest()


def examples(split, dialogue, descriptions, token):
    key = (split, dialogue["dialogue_id"])
    for t, turn in enumerate(dialogue["turns"]):
        text = turn["utterance"]
        if turn["speaker"] != "USER" or len(text) < 13 or len(turn["frames"]) != 1:
            continue
        frame = turn["frames"][0]
        service, slots = frame["service"], frame["slots"]
        repeats = Counter(item["slot"] for item in slots)
        for item in slots:
            slot = item["slot"]
            if repeats[slot] != 1:
                continue
            a, b = item["start"], item["exclusive_end"]
            if not 0 <= a < b <= len(text):
                raise ValueError("Invalid annotated span")
            value = text[a:b]
            if len(value) < 2 or not value.isalpha():
                continue
            idx = token(value)
            if idx is not None:
                field, alternate = descriptions[service, slot]
                yield Example(
                    key,
                    t,
                    service,
                    slot,
                    text,
                    field,
                    alternate,
                    value,
                    idx,
                    len(slots),
                )


def candidates(blob, token):
    schemas = dict(
        documents(blob, r"(?:sgd_x/data/v5/)?(?:train|dev|test)/schema\.json")
    )
    descriptions = {
        s: slot_map(
            schemas[s + "/schema.json"], schemas[f"sgd_x/data/v5/{s}/schema.json"]
        )
        for s in SPLITS
    }
    bank = {
        service.rsplit("_", 1)[0]: []
        for schema in descriptions.values()
        for service, _ in schema
    }
    seen, totals = set(), Counter()
    for name, rows in documents(blob, r"(?:train|dev|test)/dialogues_\d+\.json"):
        split = name.split("/")[0]
        for dialogue in rows:
            key = (split, dialogue["dialogue_id"])
            if key in seen:
                raise ValueError("Repeated source dialogue ID")
            seen.add(key)
            totals[split] += 1
            for item in examples(split, dialogue, descriptions[split], token):
                bank[item.service.rsplit("_", 1)[0]].append(item)
    if totals != {"train": 16142, "dev": 2482, "test": 4201}:
        raise ValueError("Missing original dialogues")
    return bank, dict(totals)


def select(bank, n=80):
    """Smallest eligible dialogue pool first, then shuffle into blocks independently."""
    available = {
        name: {
            "candidates": len(rows),
            "dialogues": len({r.dialogue for r in rows}),
            "utterances": len({normalized(r.text) for r in rows}),
        }
        for name, rows in bank.items()
    }
    used, texts = set(), set()
    selected = {}
    for name in sorted(bank, key=lambda k: (available[k]["dialogues"], k)):
        if min(available[name].values()) < n:
            continue
        chosen = []
        for item in sorted(bank[name], key=lambda r: r.priority("sample")):
            text = normalized(item.text)
            if item.dialogue in used or text in texts:
                continue
            used.add(item.dialogue)
            texts.add(text)
            chosen.append(item)
            if len(chosen) == n:
                break
        if len(chosen) != n:
            raise ValueError("Cannot fill the prespecified quota for " + name)
        selected[name] = sorted(chosen, key=lambda r: r.priority("order"))
    return selected, available


def describe(groups):
    """Counts only. Arrays follow fit, vote, audit and grade, in that order."""
    blocks = [
        [r for g in groups for r in g[a:b]]
        for a, b in ((0, 16), (16, 32), (32, 48), (48, 80))
    ]
    rows = [r for block in blocks for r in block]
    fit = {r.token for r in blocks[0]}
    practice = {r.token for block in blocks[:3] for r in block}
    grade = {r.token for r in blocks[-1]}
    result = {
        "dialogues": len({r.dialogue for r in rows}),
        "utterances": len({normalized(r.text) for r in rows}),
        "by_split": {s: sum(r.dialogue[0] == s for r in rows) for s in SPLITS},
        "single_slot": sum(r.annotations == 1 for r in rows),
        "multi_slot": sum(r.annotations > 1 for r in rows),
        "distinct_service_slots": len({(r.service, r.slot) for r in rows}),
        "distinct_targets": len(practice | grade),
        "distinct_practice_targets": len(practice),
        "distinct_grade_targets": len(grade),
        "shared_practice_grade_targets": len(practice & grade),
        "grade_rows_seen_in_fit": sum(r.token in fit for r in blocks[-1]),
        "grade_rows_seen_in_practice": sum(r.token in practice for r in blocks[-1]),
    }
    for name in ("field", "alternate"):
        result["literal_in_" + name] = [
            sum(r.target in getattr(r, name) for r in block) for block in blocks
        ]
        result["whole_word_in_" + name] = [
            sum(
                bool(re.search(r"\b" + re.escape(r.target) + r"\b", getattr(r, name)))
                for r in block
            )
            for block in blocks
        ]
    return result


def prepare(blob, token):
    bank, totals = candidates(blob, token)
    selected, available = select(bank)
    domains = sorted(selected)
    if len(domains) != 16 or tuple(sorted(set(bank) - set(domains))) != EXCLUDED:
        raise ValueError("Changed domain eligibility")
    groups = [selected[d] for d in domains]
    private = {
        "inputs": [
            [{"text": r.text, "field": r.field, "alternate": r.alternate} for r in g]
            for g in groups
        ],
        "practice": [[r.token for r in g[:48]] for g in groups],
        "grade": [[r.token for r in g[48:]] for g in groups],
    }
    files = {name: encode(data) for name, data in private.items()}
    detail = {d: describe([selected[d]]) for d in domains}
    overall = describe(groups)
    if overall["dialogues"] != overall["utterances"] or overall["dialogues"] != 1280:
        raise ValueError("Repeated dialogue or utterance")
    # These are descriptive counts after selection. The four held-out domains
    # have the same index modulo four in the alphabetically ordered study.
    for i, domain in enumerate(domains):
        earlier = [g for j, g in enumerate(groups) if j % 4 != i % 4]
        for end, block in ((16, "fit"), (48, "practice")):
            seen = {r.token for g in earlier for r in g[:end]}
            detail[domain]["grade_rows_seen_in_12_training_" + block] = sum(
                r.token in seen for r in groups[i][48:]
            )
    for block in ("fit", "practice"):
        overall["grade_rows_seen_in_own_" + block] = sum(
            d["grade_rows_seen_in_" + block] for d in detail.values()
        )
        key = "grade_rows_seen_in_12_training_" + block
        overall[key] = sum(d[key] for d in detail.values())
    manifest = {
        "source": {
            "repository": REPO,
            "revision": REV,
            "archive_sha256": ARCHIVE_SHA,
            "variant": "v5",
            "dialogues": totals,
        },
        "tokenizer_sha256": TOKENIZER_SHA,
        "seed": SEED,
        "domains": domains,
        "excluded": EXCLUDED,
        "allocation": list(selected),
        "blocks": BLOCKS,
        "block_order": list(BLOCKS),
        "available": available,
        "selected": detail,
        "overall": overall,
        "files": {name: sha256(data).hexdigest() for name, data in files.items()},
    }
    return encode(manifest), files


def metadata():
    raw = MANIFEST.read_bytes()
    record = json.loads(raw)
    files = record["files"]
    if (
        encode(record) != raw
        or record["seed"] != SEED
        or record["source"]["revision"] != REV
        or record["source"]["archive_sha256"] != ARCHIVE_SHA
        or record["source"]["variant"] != "v5"
        or record["tokenizer_sha256"] != TOKENIZER_SHA
        or record["blocks"] != BLOCKS
        or record["block_order"] != list(BLOCKS)
        or tuple(record["excluded"]) != EXCLUDED
        or record["domains"] != sorted(set(record["domains"]))
        or len(record["domains"]) != 16
        or set(record["selected"]) != set(record["domains"])
        or set(files) != set(FILES)
        or any(not re.fullmatch("[a-f0-9]{64}", h) for h in files.values())
    ):
        raise ValueError("Changed field-test manifest")
    return record


def check():
    return sha256(encode(metadata())).hexdigest()


def load(name):
    """Open just one verified bank, without touching the other two."""
    if name not in FILES:
        raise ValueError("Unknown field-test file")
    digest = metadata()["files"][name]
    blob = (CACHE / (name + ".json")).read_bytes()
    if sha256(blob).hexdigest() != digest:
        raise ValueError("Changed " + name + " file")
    bank = json.loads(blob)
    size = {"inputs": 80, "practice": 48, "grade": 32}[name]
    if len(bank) != 16 or any(len(group) != size for group in bank):
        raise ValueError("Unexpected field-test dimensions")
    for group in bank:
        for item in group:
            if name == "inputs":
                if set(item) != {"text", "field", "alternate"} or not all(
                    isinstance(v, str) and v for v in item.values()
                ):
                    raise ValueError("Invalid field-test request")
            elif type(item) is not int or item < 0:
                raise ValueError("Invalid token ID")
    return bank


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("fetch", "prepare", "verify"))
    cli.add_argument("--tokenizer", type=Path, default=TOKENIZER)
    args = cli.parse_args()
    blob = archive(download=args.stage != "verify")
    if args.stage == "fetch":
        print("Verified SGD archive", ARCHIVE_SHA)
        return
    report, files = prepare(blob, encoder(args.tokenizer))
    if MANIFEST.exists() and MANIFEST.read_bytes() != report:
        raise ValueError("Rebuilt counts or digests disagree with published cohort")
    if args.stage == "prepare":
        for name, data in files.items():
            write_once(CACHE / (name + ".json"), data)
        write_once(MANIFEST, report)
    if MANIFEST.read_bytes() != report:
        raise ValueError("Expected registered cohort")
    print("Verified 16 domains, 1,280 utterances and three file digests.", check())


if __name__ == "__main__":
    main()
