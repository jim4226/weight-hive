"""Only the curator opens the original subject files. Forecasts use the split prompts."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import re
from concurrent.futures import ThreadPoolExecutor

from prospect import tasks

ROOT = Path("cache/beyond")
PUBLIC = Path("results/beyond")
INDEX = Path("beyond/inputs.json")
CATALOG = PUBLIC / "sample.json"
N = 40
SEED = "wh-cross-format-1"
# Screened before model evaluation. These subjects yielded 11, 11 and 15
# eligible rows respectively under the same format and length constraints.
EXCLUDED = (
    "high_school_european_history",
    "high_school_us_history",
    "high_school_world_history",
)
FORMATS = ("AB", "BA", "CD", "ABCD")
REJECT = re.compile(
    r"\b(?:above|below|preceding|aforementioned|previous (?:answer|option)s?)\b"
    r"|\b(?:all|none|both|either|neither|any) (?:of )?(?:these|those|them|the other|the options|the answers)\b"
    r"|\b(?:option|alternative|choice|answer) [(]?[a-d]\b"
    r"|\b[a-d][.)]? (?:and|or|&|or both) [(]?[a-d]\b"
    r"|\([a-d]\)|\b(?:all|none) of (?:the )?(?:other|four|three)\b",
    re.I,
)


def pin():
    ids = json.loads(INDEX.read_bytes())
    if (
        ids["dataset"] != "cais/mmlu"
        or not re.fullmatch("[a-f0-9]{40}", ids["revision"])
        or len(ids["subjects"]) != 24
        or any(not re.fullmatch("[a-z_]+", key) for key in ids["subjects"])
    ):
        raise ValueError("Unexpected subject list")
    return ids


def save(p, raw):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.is_file():
        with p.open("xb") as f:
            f.write(raw)
    if p.read_bytes() != raw:
        raise ValueError(f"Different existing file {p}")


def subjects():
    return tuple(key for key in pin()["subjects"] if key not in EXCLUDED)


def path(key):
    return ROOT / "source" / (key + ".parquet")


def fetch():
    from hive.intent_data import fetch as download

    spec = pin()

    def get(key):
        url = f"https://huggingface.co/datasets/cais/mmlu/resolve/{spec['revision']}"
        url += f"/{key}/test-00000-of-00001.parquet"
        download(url, path(key), spec["subjects"][key])

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(get, spec["subjects"]))


def select(subject, records, dedup, count=N):
    def key(*fields):
        return tasks.hashed([SEED, subject, *fields])

    prompts, targets, row_ids = [], [], []
    for i in sorted(range(len(records)), key=lambda n: key("row", n)):
        r = records[i]
        if r["subject"] != subject:
            raise ValueError("Subject mismatch")
        stem = r["question"].strip()
        options = [item.strip() for item in r["choices"]]
        if len(options) != 4 or not 0 <= r["answer"] < 4:
            raise ValueError("Expected four choices")
        if (
            not tasks.okay(stem, 750)
            or any(not tasks.okay(s, 220) for s in options)
            or len(set(map(tasks.normalize, options))) != 4
            or any(REJECT.search(s) for s in [stem, *options])
            or not dedup.admit(stem)
        ):
            continue
        correct = r["answer"]
        # Distractor selection and ordering use different hash domains. Order
        # doesn't depend on correctness, and all cyclic rotations are scored.
        order = sorted(range(4), key=lambda j: key("order", i, j))
        # XOR with 1, 2 or 3 selects one of the three perfect matchings
        # *before* we retain the pair containing the keyed answer. Either
        # member of a selected pair would have produced the identical pair.
        partner = 1 + int(key("matching", i), 16) % 3
        wrong = correct ^ partner
        pair = [j for j in order if j in (correct, wrong)]
        prompts.append(
            dict(
                stem=stem,
                pair=[options[j] for j in pair],
                full=[options[j] for j in order],
            )
        )
        targets.append([pair.index(correct), order.index(correct)])
        row_ids.append(i)
        if len(prompts) == count:
            return prompts, targets, row_ids
    raise ValueError(f"Only {len(prompts)} eligible rows in {subject}")


def build():
    from hive.intent_data import digest
    import pyarrow.parquet as parquet

    dedup = tasks.Dedup()
    for unit in tasks.load("inputs"):
        for row in unit["text"]:
            dedup.admit(row)
    meta = {"source": digest(INDEX), "original": digest(tasks.MANIFEST), "subjects": {}}
    for subject, source in pin()["subjects"].items():
        if subject in EXCLUDED:
            continue
        if digest(path(subject)) != source:
            raise ValueError("Source file changed")
        table = parquet.read_table(path(subject))
        prompts, truth, ids = select(subject, table.to_pylist(), dedup)
        meta["subjects"][subject] = dict(
            rows=ids,
            n=len(table),
            prompts=tasks.hashed(prompts),
            truth=tasks.hashed(truth),
        )
        for name, content in (("prompts", prompts), ("truth", truth)):
            save(
                ROOT / "matched" / name / (subject + ".json"), tasks.serialize(content)
            )
    save(CATALOG, tasks.serialize(meta))


def read(subject, name="prompts"):
    if name not in ("truth", "prompts") or subject not in subjects():
        raise ValueError("Unknown subject or split")
    meta = json.loads(CATALOG.read_bytes())
    d = json.loads((ROOT / "matched" / name / (subject + ".json")).read_bytes())
    if tasks.hashed(d) != meta["subjects"][subject][name] or len(d) != N:
        raise ValueError("Modified input bank")
    return d


def prompt(item, symbols, shift):
    if symbols not in FORMATS or not 0 <= shift < len(symbols):
        raise ValueError("Unexpected format")
    choices = item["pair" if len(symbols) == 2 else "full"]
    rows = [
        f"{s}. {choices[(i + shift) % len(symbols)]}" for i, s in enumerate(symbols)
    ]
    symbols = "".join(sorted(symbols))
    codes = ", ".join(symbols[:-1]) + " or " + symbols[-1]
    return (
        "Answer the question by choosing one option. Return only the letter "
        + codes
        + " for the matching answer option.\nQuestion: "
        + item["stem"]
        + "\n"
        + "\n".join(rows)
        + "\nOutput the letter only."
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=("fetch", "select"))
    action = ap.parse_args().step
    if action == "fetch":
        fetch()
    else:
        build()
    print(
        action,
        "verified",
        len(pin()["subjects"]) if action == "fetch" else len(subjects()),
        "subjects",
    )


if __name__ == "__main__":
    main()
