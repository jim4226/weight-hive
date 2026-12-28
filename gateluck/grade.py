"""Open the new answer key only after verifying both complete forecast commitments."""

from __future__ import annotations

import json

import numpy as np

from probation import fresh
from probation import predict as base
from prospect import plan, seal, tasks

from . import run
from . import summary as s


def score(model, truth, source, reference):
    """Pool correct counts by task. A missing target is 3 and a padded prediction is 2."""
    keys = np.full((len(plan.STUDY), base.SIZE), 3, dtype=np.uint8)
    sizes = []
    for t, i in enumerate(plan.STUDY):
        values = truth.get(i, [])
        sizes.append(len(values))
        keys[t, : len(values)] = values
    counts = {
        name: {
            field: np.zeros((5, 55) if field == "panel" else (55,), dtype=np.int64)
            for field in s.FIELDS
        }
        for name in s.NAMES
    }
    records = {name: [] for name in s.NAMES}
    for k, (_, _, _, panel, order) in enumerate(s.RUNS, 1):
        prior = base.unpack(base.path(model, k))
        data = base.unpack(run.path(model, k))
        if (
            seal.digest(data) != source["hashes"][k - 1]
            or seal.digest(prior) != reference["hashes"][k - 1]
        ):
            raise ValueError("Changed prediction during grading")
        for i, tag in enumerate(s.NAMES):
            h, idx = (prior, run.REFERENCE) if i == 0 else (data, i - 1)
            records[tag].append(run.record(h["paths"][idx]))
            for field in s.FIELDS:
                which = "probes" if i == 0 and field == "panel" else field
                indices = np.array(panel if field == "panel" else order) - plan.STUDY[0]
                counts[tag][field][..., indices] += (h[which][idx] == keys[indices]).sum(-1)
    return {
        "model": model,
        "forecasts": tasks.hashed(source),
        "reference": tasks.hashed(reference),
        "sizes": sizes,
        "counts": {tag: {f: a.tolist() for f, a in rows.items()} for tag, rows in counts.items()},
        "records": records,
    }


def grade():
    if s.LOCK.read_bytes() != run.manifest():
        raise ValueError("Verify both sealed experiments before grading")
    experiments = json.loads(s.LOCK.read_bytes())["experiments"]
    references = json.loads(base.LOCK.read_bytes())["experiments"]
    commitment = s.sha(s.LOCK)
    truth = fresh.answers()
    for model in s.MODELS:
        raw = score(model, truth, experiments[model], references[model])
        raw["commitment"] = commitment
        summary = s.scores(raw)
        base.write_once(s.OUT / f"{model}-counts.json", tasks.serialize(raw))
        base.write_once(s.OUT / f"{model}-summary.json", tasks.serialize(summary))
        print(model, summary["contrasts"]["probation-adaptive"], flush=True)
    base.write_once(s.RELEASE, s.release(s.OUT))
    print("Release", s.sha(s.RELEASE))


if __name__ == "__main__":
    grade()
