"""Verify the shelf experiment with only the Python standard library."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
if __package__:
    from . import audit_blind as old, audit_shelf_rows as rows
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT / "tools"))
    import audit_blind as old
    import audit_shelf_rows as rows

require, same, items = old.require, old.same, old.items
PATH = ROOT / "results/shelf"
ORDER = "d4036cfdfea49fd1f84befe633bda54bfa88521d2d01a02f9893da0addf4318f"
LOCK = "8a0d3483acbd1ee41858bb7c594d758cfb9fbd92bd9d3833515abd776d5f5cb3"
PIN = "9705b3f82c83f57c87ff2e29cbb4203a66a37f290fb82e9a2f8d70a7397f5b3c"
NAMES = (
    "shelf/source.md shelf/design.md shelf/source.py shelf/engine.py shelf/place.py "
    "shelf/policy.py shelf/text.py shelf/live.py shelf/score.py shelf/study.py "
    "direct/run.py hive/live_check.py hive/extract.py hive/intent_data.py"
).split()


def load(file, expected):
    data = file.read_bytes()
    require(
        expected is not None and sha256(data).hexdigest() == expected,
        f"Wrong fingerprint for {file.name}",
    )
    return json.loads(data, object_pairs_hook=old.old.unique)


def protocol():
    old.verify(lock_only=True)
    plan = load(PATH / "lock.json", LOCK)
    same(plan["old_lock"], old.ARCHIVE["lock.json"], "Old lock")
    same(
        plan["files"],
        {k: sha256((ROOT / k).read_bytes()).hexdigest() for k in NAMES},
        "Shelf protocol or code changed",
    )
    return plan


def independent(summary, cells):
    """Accumulate by observed effective subset without calling the experiment reducer."""
    for name in (
        "chosen",
        "simple",
        "online",
        "simple_online",
        "reactive",
        "leave",
        "tools",
        "shared",
        "identity",
        "nearest",
        "lexical",
        "temporary",
        "text_identity",
        "text_routed",
        "text_lexical",
        "text_preview",
        "hybrid",
    ):
        totals = {k: Counter() for k in ("returning", "new", "all")}
        for row in cells:
            for i, owner in enumerate(row["owner"]):
                bit = row["routed"][i]
                calls = 0
                if name in row["decisions"]:
                    mask = row["decisions"][name][i]
                    installed = 0 if mask < 0 else mask
                    calls = int(mask >= 0 and bit and not (installed & bit))
                    used = installed + (bit if calls else 0)
                    values = row["weights"][i][used]
                elif name.startswith("text_"):
                    key = name[5:]
                    selected = row["owner" if key == "identity" else key][i]
                    values = row["text"][i][[0, 1, 2, 4, 8].index(selected)]
                elif name == "hybrid":
                    values = row["hybrid"][i]
                    calls = int(row["preview"][i] != 0)
                else:
                    index = dict(
                        leave=0,
                        shared=15,
                        tools=bit,
                        identity=owner,
                        nearest=row["nearest"][i],
                        lexical=row["lexical"][i],
                        temporary=row["temporary"][i],
                    )[name]
                    values = row["weights"][i][index]
                    if name != "shared":
                        calls = index.bit_count()
                loss, correct, repairs, breaks = values
                for part in ("returning" if owner else "new", "all"):
                    totals[part].update(
                        nats=loss,
                        correct=correct,
                        repaired=repairs,
                        spoiled=breaks,
                        calls=calls,
                        requests=1,
                        targets=96,
                    )
        for k, v in totals.items():
            expected = summary["methods"][name][k]
            require(
                isclose(v.pop("nats") / v["targets"], expected["nats"], abs_tol=1e-10, rel_tol=0),
                "Independent loss " + name,
            )
            for field, value in v.items():
                same(expected[field], value, "Independent count " + name + "/" + field)


def check(cells, plan):
    cutoff = plan["rules"]["weights"]["thresholds"]["activation"]
    items(cells, plan["groups"], "Shelves")
    for i, cell in enumerate(cells):
        try:
            rows.check(cell, cutoff, plan["request_order"] + i, i < plan["live_groups"])
        except ValueError as exc:
            raise ValueError(f"Group {i + 1}. {exc}") from exc
    owners = bytes(x for cell in cells for x in cell["owner"])
    require(sha256(owners).hexdigest() == ORDER, "Ordered source assignments changed")


def verify():
    plan = protocol()
    record = load(PATH / "summary.json", PIN)
    old.fields(record, "lock torch device restored summary rows", "Archive")
    same(
        [record["lock"], record["torch"], record["device"], record["restored"]],
        [LOCK, "2.5.1+cu121", "cuda", True],
        "Execution metadata",
    )
    check(record["rows"], plan)
    independent(record["summary"], record["rows"])
    # Only execute the pinned standard-library reducer after checking it against
    # the original public digest. Compare every estimate, interval and denominator.
    module = runpy.run_path(str(ROOT / "shelf/score.py"))
    same([module["DRAWS"], module["SEED"]], [plan["draws"], plan["seed"]], "Bootstrap")
    same(record["summary"], module["report"](record["rows"]), "Rebuilt summary")
    return record


if __name__ == "__main__":
    try:
        data = verify()
    except (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError) as error:
        sys.exit(f"Shelf check failed. {error}")
    results = data["summary"]
    primary = results["comparisons"]["chosen_over_simple"]
    print(
        f"Checked {results['groups']} groups, {results['requests']} requests and "
        f"{results['targets']:,} targets. Rebuilt all paired intervals."
    )
    print(f"Saved {primary['nats']:.6f} nats per token for separate placement decisions.")
    print("Verified the archived observations. No model was run.")
