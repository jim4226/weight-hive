"""Reconstruct schedule costs and check physical verification sample selection."""

import argparse
from collections import Counter
from functools import lru_cache
import gzip
import json
from pathlib import Path


def check(model, directory):
    trace = json.loads(gzip.decompress((directory / (model + "-decisions.json.gz")).read_bytes()))
    audit = json.loads((directory / (model + "-physical.json")).read_bytes())
    seal = json.loads((directory / "commitment.json").read_bytes())
    if audit["prediction"] != seal["models"][model]["stamp"]:
        raise ValueError("Physical verification checked a different version")
    if not (audit["model"] == model and audit["rows"] == [0, 13, 26, 39]
            and audit["timings"] == [0, 9, 19, 29] and len(audit["checks"]) == 2):
        raise ValueError("Verification design changed")
    unique = set()

    @lru_cache(maxsize=2048)
    def lookup(menu):
        unique.add(menu)

    totals = Counter()
    for h, history in enumerate(trace):
        expected = []
        for arm, rows in enumerate(history["rows"]):
            seen = set()
            for t, row in enumerate(rows):
                _, action, new, edit, old, past = row[:6]
                lookup((new + old, edit + past, edit + old))
                lookup((new + old,) * 3)
                select = t in (0, 9, 19, 29) or (action > 0 and action not in seen)
                if select:
                    expected.append([arm, t])
                seen.add(action)
        if h > 1:
            continue
        record = audit["checks"][h]
        n = len(expected)
        old = record["answer_check"]
        for tag, value in (
            ("samples", expected), ("selected", n), ("installs", 2*n),
            ("restores", 2*n), ("digits", 12*n), ("restored", True),
        ):
            if record[tag] != value:
                raise ValueError(f"{model} {h} {tag} changed")
        for tag in ("selected", "installs", "digits", "wrong_digit",
                    "menu_mismatch", "deployed_mismatch", "changed_installs"):
            totals[tag] += record[tag]
        for tag in ("rows", "disagreements", "archived_rows", "archived_disagreements"):
            totals[tag] += old[tag]
        if old["rows"] != n * 8 or old["archived_rows"] != n * 8:
            raise ValueError("Physical answer count changed")
    info = lookup.cache_info()
    if info.hits + info.misses != 296 * 30 * 3 * 2:
        raise ValueError("Unexpected menu count")
    return dict(totals, lookup_hits=info.hits, batch_misses=info.misses,
                distinct_menus=len(unique), menu_prompts=6 * info.misses,
                capture_prompts=37*96*2, capture_batches=37*16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repository", type=Path)
    directory = parser.parse_args().repository / "results" / "replaycheck"
    for model in ("large", "qwen", "smol"):
        print(model, json.dumps(check(model, directory), sort_keys=True))
