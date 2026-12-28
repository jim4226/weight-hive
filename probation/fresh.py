"""Prepare a balanced second set of questions for previously studied NI tasks.

Only --prepare inspects candidate annotations. Prediction uses inputs() and
grading uses answers(). Each checks its own file against the public manifest.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from prospect import fetch, plan, registration, tasks

ROOT = Path("cache/probation")
MANIFEST = Path("results/probation/questions.json")
SEED = "weight-hive-probation-questions-v1"
MINIMUM, MAXIMUM = 8, 16


def sources():
    return dict(
        protocol=registration.check(),
        revision=fetch.REV,
        original=sha256(tasks.MANIFEST.read_bytes()).hexdigest(),
        files={
            path: sha256(Path(path).read_bytes()).hexdigest()
            for path in ("probation/fresh.py", "prospect/tasks.py", "prospect/fetch.py")
        },
        seed=SEED,
        per_class=[MINIMUM, MAXIMUM],
    )


def exclusions(previous, demonstrations):
    """Index every original input and every demo, including overlapping demos."""
    guard = tasks.Dedup()
    for text in previous:
        if not guard.admit(text):
            raise ValueError("Duplicate in the input or retained question bank")
    for text in demonstrations:
        if guard.admit(text):
            continue
        words = tasks.words(text)
        if not words or words in guard.exact:
            continue
        # A rejected near-duplicate can exclude other questions that its neighbor
        # does not. Preserve it as an anchor in the original Dedup shingle index.
        shingles = {words[i : i + 5] for i in range(len(words) - 4)}
        guard.exact.add(words)
        for group in shingles:
            guard.by[group].append(len(guard.counts))
        guard.counts.append(len(shingles))
    return guard


def select(name, source, unit, guard):
    """Admit candidates in deterministic priority order, then shuffle independently."""
    options = unit["options"]
    labels = {tasks.normalize(s): i for i, s in enumerate(options)}
    if (
        len(options) != 2
        or len(labels) != 2
        or source["Definition"][0].strip() != unit["instruction"]
    ):
        raise ValueError("The task definition or options changed")
    buckets = [[], []]
    for row in sorted(
        source["Instances"], key=lambda r: tasks.hashed([SEED, "draw", name, r["id"]])
    ):
        text = row["input"]
        # Exclude all previous word sequences before consulting the annotation.
        if not tasks.okay(text, 820) or tasks.words(text) in guard.exact:
            continue
        if len(row["output"]) != 1:
            continue
        label = labels.get(tasks.normalize(row["output"][0]))
        if label is None:
            raise ValueError("Unexpected option in the pinned source")
        if len(buckets[label]) == MAXIMUM or not guard.admit(text):
            continue
        buckets[label].append((row["id"], text, label))
        if min(map(len, buckets)) == MAXIMUM:
            break
    n = min(map(len, buckets))
    kept = buckets[0][:n] + buckets[1][:n] if n >= MINIMUM else []
    kept.sort(key=lambda row: tasks.hashed([SEED, "order", name, row[0]]))
    discarded = sum(map(len, buckets)) - len(kept)
    return (
        dict(instruction=unit["instruction"], options=options, text=[v[1] for v in kept]),
        [v[2] for v in kept],
        discarded,
    )


def collect():
    metadata = json.loads(tasks.MANIFEST.read_bytes())
    raw_tasks = metadata["tasks"]
    original = tasks.load("inputs")
    if (
        metadata["revision"] != fetch.REV
        or metadata["dev"] != tasks.DEV
        or tuple(metadata["sizes"]) != tasks.SIZE
        or len(raw_tasks) != len(original)
        or tuple(range(tasks.DEV, len(original))) != plan.STUDY
        or any(len(u["text"]) != sum(tasks.SIZE) for u in original)
    ):
        raise ValueError("Unexpected original cohort")
    previous = [s for u in original for s in u["text"]]
    demos = []
    # Load one pinned source at a time. Demonstrations from later tasks and
    # the five pilot tasks must also be excluded from the first study task.
    for item in raw_tasks:
        source = tasks.read(item["name"], item["blob"])
        for name in ("Positive Examples", "Negative Examples"):
            demos.extend(row["input"] for row in source.get(name, []) if row.get("input"))
    guard = exclusions(previous, demos)
    prompts, keys, excluded = {}, {}, {}
    for i in plan.STUDY:
        item = raw_tasks[i]
        source = tasks.read(item["name"], item["blob"])
        unit, values, discarded = select(item["name"], source, original[i], guard)
        if values:
            prompts[str(i)], keys[str(i)] = unit, values
        else:
            excluded[str(i)] = "fewer than eight unique eligible questions per class"
        if discarded:
            # Do not let discarded rows block a later task. Rebuild only when
            # the capped buckets differed in length or the task was excluded.
            retained = [s for u in prompts.values() for s in u["text"]]
            guard = exclusions(previous + retained, demos)
    if not prompts:
        raise ValueError("No eligible tasks")
    counts = {k: len(u["text"]) for k, u in prompts.items()}
    return (
        prompts,
        keys,
        dict(
            prior_questions=len(previous),
            demonstration_inputs=len(demos),
            retained=len(prompts),
            excluded=excluded,
            counts=counts,
            questions=sum(counts.values()),
        ),
    )


def write_once(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as dest:
            dest.write(raw)
    except FileExistsError:
        if path.read_bytes() != raw:
            raise ValueError(f"Refusing to replace {path}") from None


def prepare():
    origin = sources()
    prompts, keys, summary = collect()
    files = {"inputs": tasks.serialize(prompts), "answers": tasks.serialize(keys)}
    report = dict(
        source=origin,
        hashes={k: sha256(raw).hexdigest() for k, raw in files.items()},
        **summary,
    )
    if sources() != origin:
        raise ValueError("Split sources changed during preparation")
    outputs = {ROOT / (k + ".json"): raw for k, raw in files.items()}
    outputs[MANIFEST] = tasks.serialize(report)
    for path, raw in outputs.items():
        if path.exists() and path.read_bytes() != raw:
            raise ValueError(f"Refusing to replace {path}")
    for path, raw in outputs.items():
        write_once(path, raw)
    return report


def metadata():
    raw = MANIFEST.read_bytes()
    record = json.loads(raw)
    counts = record["counts"]
    excluded = set(record["excluded"])
    if (
        tasks.serialize(record) != raw
        or record["source"] != sources()
        or set(record["hashes"]) != {"inputs", "answers"}
        or any(not re.fullmatch("[0-9a-f]{64}", h) for h in record["hashes"].values())
        or set(counts) | excluded != set(map(str, plan.STUDY))
        or set(counts) & excluded
        or record["prior_questions"] != (tasks.DEV + len(plan.STUDY)) * sum(tasks.SIZE)
        or record["retained"] != len(counts)
        or not counts
        or any(
            type(n) is not int or n % 2 or not 2 * MINIMUM <= n <= 2 * MAXIMUM
            for n in counts.values()
        )
        or sum(counts.values()) != record["questions"]
    ):
        raise ValueError("Fresh question registration changed")
    return record


def check():
    """Verify the public split and its sources without opening either local bank."""
    return tasks.hashed(metadata())


def _bank(name):
    if name not in ("inputs", "answers"):
        raise ValueError("Unknown fresh split")
    spec = metadata()
    raw = (ROOT / (name + ".json")).read_bytes()
    if sha256(raw).hexdigest() != spec["hashes"][name]:
        raise ValueError("Fresh " + name + " digest changed")
    bank = json.loads(raw)
    if set(bank) != set(spec["counts"]):
        raise ValueError("Fresh task IDs changed")
    result = {}
    for i in plan.STUDY:
        if str(i) not in bank:
            continue
        value = bank[str(i)]
        n = spec["counts"][str(i)]
        if name == "inputs":
            if (
                set(value) != {"options", "text", "instruction"}
                or len(value["options"]) != 2
                or len(value["text"]) != n
            ):
                raise ValueError("Unexpected prompt structure")
        elif (
            len(value) != n
            or any(type(y) is not int or y not in (0, 1) for y in value)
            or 2 * sum(value) != n
        ):
            raise ValueError("Unexpected fresh answer structure")
        result[i] = value
    return result


def inputs():
    return _bank("inputs")


def answers():
    """For grading only, after predictions have been committed."""
    return _bank("answers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", required=True)
    parser.parse_args()
    spec = prepare()
    print("Retained", spec["retained"], "tasks and", spec["questions"], "questions")
    print("Excluded", len(spec["excluded"]), "tasks. Manifest SHA-256", check())
