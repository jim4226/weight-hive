"""Pin and prepare a binary BIG-bench derivative. No weights or source rows are published.

Use the bbseqio split recipe at the pinned revision. Training rows supply the
16 fit, 16 menu and 16 audit examples. All evaluation items are validation rows.
The adaptation code has no reason to open the resulting evaluation key.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import random
import time
from urllib.request import urlopen

from prospect import tasks
from prospect.fetch import blob_id

REV = "092b196c1f8f14a54bbc62f24759d43bde46dd3b"
BASE = f"https://raw.githubusercontent.com/google/BIG-bench/{REV}/bigbench/benchmark_tasks/"
ROOT = Path("cache/replaycheck")
OUT = Path("results/replaycheck")
META = OUT / "tasks.json"
CANDIDATES = """
abstract_narrative_understanding/4_distractors
arithmetic/3_digit_addition
color/rgb
contextual_parametric_knowledge_conflicts
date_understanding
disambiguation_qa
discourse_marker_prediction
elementary_math_qa/question_only
epistemic_reasoning
fact_checker/fever
formal_fallacies_syllogisms_negation
geometric_shapes
goal_step_wikihow/step_ordering
hyperbaton
implicatures
intent_recognition
language_identification
logic_grid_puzzle
logical_deduction/five_objects
logical_fallacy_detection
metaphor_boolean
moral_permissibility
movie_dialog_same_or_different
movie_recommendation
navigate
play_dialog_same_or_different
presuppositions_as_nli
question_selection
reasoning_about_colored_objects
rhyming/rhyme_multiple_choice
ruin_names
social_iqa
social_support
sports_understanding
strategyqa
temporal_sequences
timedial
tracking_shuffled_objects/three_objects
unit_conversion/si_conversion
vitaminc_fact_verification
""".split()


def rank(*parts):
    return tasks.hashed(["wh-fresh-bb-v1", *parts])


def get(name, blob=None):
    if name not in CANDIDATES:
        raise ValueError("Unknown subset")
    f = ROOT / "bb" / name / "task.json"
    if f.exists():
        content = f.read_bytes()
    elif blob:
        for attempt in range(3):
            try:
                with urlopen(BASE + name + "/task.json", timeout=100) as r:
                    content = r.read(32 * 1024**2)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        if blob_id(content) != blob:
            raise ValueError("Source digest differs: " + name)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(content)
    else:
        raise FileNotFoundError(name)
    if blob and blob_id(content) != blob:
        raise ValueError("Source digest differs: " + name)
    return content


def partition(d):
    # json_task.py removes duplicates by json.dumps, preserving insertion order.
    unique = {}
    for row in d["examples"]:
        unique.setdefault(json.dumps(row), row)
    rows = list(unique.values())
    random.Random(42).shuffle(rows)
    n = len(rows) - max(int(0.2 * len(rows)), 16)
    return rows[:n], rows[n:]


def convert(row, name, instruction):
    x = row.get("input")
    choices = row.get("target_scores", {})
    if not isinstance(x, str) or not tasks.okay(x.strip(), 820):
        return
    if len(choices) < 2 or set(choices.values()) != {0, 1} or sum(choices.values()) != 1:
        return
    if any(not tasks.okay(y.strip(), 360) for y in choices):
        return
    right = next(y for y in choices if choices[y])
    negative = min((y for y in choices if not choices[y]), key=lambda y: rank(name, "foil", x, y))
    a, b = sorted((right, negative), key=lambda y: rank(name, "option", y))
    if len(x + a + b + instruction) > 1100 or tasks.normalize(a) == tasks.normalize(b):
        return
    return dict(text=x.strip(), options=[a.strip(), b.strip()]), int(b == right)


def episode(d, name, seen):
    prefix = (d.get("task_prefix") or d.get("description") or "").strip()
    if not tasks.okay(prefix, 400):
        return
    m = tasks.Dedup()
    unit = dict(instruction=prefix, rows=[])
    key = []
    source_sizes = []
    for part, examples in enumerate(partition(d)):
        source_sizes.append(len(examples))
        if len(examples) < 48:
            return
        pools = [[], []]
        for row in sorted(examples, key=lambda x: rank(name, "row", x)):
            parsed = convert(row, name, prefix)
            if not parsed:
                continue
            rr, y = parsed
            if len(pools[y]) < 24 and m.admit(rr["text"]) and seen.admit(rr["text"]):
                pools[y].append(rr)
            if min(map(len, pools)) == 24:
                break
        if min(map(len, pools)) < 24:
            return
        width = 8 if part == 0 else 24
        for start in range(0, 24, width):
            pairs = [(r, y) for y in (0, 1) for r in pools[y][start : start + width]]
            for rr, y in sorted(pairs, key=lambda t: rank(name, "mix", t[0])):
                unit["rows"].append(rr)
                key.append(y)
    return unit, key, source_sizes


def build(blobs, prior):
    units, practice, exam, names, rejected = [], [], [], [], []
    for name in sorted(blobs, key=lambda x: rank("family", x)):
        content = get(name, blobs[name])
        d = json.loads(content)
        seen = tasks.Dedup()
        for x in prior:
            if not seen.admit(x):
                raise ValueError("Prior deduplication failure")
        result = episode(d, name, seen)
        if result is None:
            print("Ineligible", name, flush=True)
            rejected.append(name)
            continue
        unit, y, sizes = result
        prior.extend(a["text"] for a in unit["rows"])
        names.append(dict(name=name, partition=sizes, sha256=sha256(content).hexdigest()))
        units.append(unit)
        practice.append(y[:48])
        exam.append(y[48:])
        print("Eligible", len(names), name, flush=True)
    files = dict(inputs=units, practice=practice, exam=exam)
    meta = dict(revision=REV, blobs=blobs, tasks=names, excluded=rejected,
                hashes={k: tasks.hashed(v) for k, v in files.items()})
    return meta, files


def source(name):
    if name not in ("inputs", "practice"):
        raise ValueError("Adaptation cannot load the exam key")
    raw = (ROOT / (name + ".json")).read_bytes()
    if sha256(raw).hexdigest() != json.loads(META.read_bytes())["hashes"][name]:
        raise ValueError("Input manifest mismatch")
    return json.loads(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true", help="Initial construction only")
    args = parser.parse_args()
    if args.register:
        if META.exists():
            raise FileExistsError("Already registered")
        blobs = {k: blob_id(get(k)) for k in CANDIDATES}
    else:
        blobs = json.loads(META.read_bytes())["blobs"]
        if set(blobs) != set(CANDIDATES):
            raise ValueError("Candidate mismatch")
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda item: len(get(*item)), blobs.items()))
    prior = [x for unit in tasks.load("inputs") for x in unit["text"]]
    meta, files = build(blobs, prior)
    if args.register:
        OUT.mkdir(parents=True, exist_ok=True)
        with META.open("xb") as f:
            f.write(tasks.serialize(meta))
    if tasks.serialize(meta) != META.read_bytes():
        raise ValueError("Unexpected selection")
    for k, v in files.items():
        (ROOT / (k + ".json")).write_bytes(tasks.serialize(v))
    print(len(meta["tasks"]), "eligible families. Exam key held separately.")


if __name__ == "__main__":
    main()
