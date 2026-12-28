"""Grade the separate baseline commitment only after grading the main study."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import design as d, reference as r, seal, sources


def release(root):
    r.register(root)
    main = json.loads((root / "commitment.json").read_bytes())
    for m in d.MODELS:
        if not (root / (m + "-counts.json.gz")).exists():
            raise ValueError("Grade the main experiment first")
        path = root / (m + "-decisions.json.gz")
        if sha256(gzip.decompress(path.read_bytes())).hexdigest() != main["models"][m]["digest"]:
            raise ValueError("Primary decision digest changed")
    exam = json.loads((d.ROOT / "exam.json").read_bytes())
    if sources.tasks.hashed(exam) != json.loads(sources.META.read_bytes())["hashes"]["exam"]:
        raise ValueError("Changed answer key")
    target = np.array(exam, dtype=np.uint8)
    if target.shape != (d.FAMILIES, d.TEST) or not np.all(target.sum(1) == d.TEST // 2):
        raise ValueError("Unexpected validation split")
    for m in d.MODELS:
        pred = np.unpackbits(r.read(m)["packed"], axis=-1)
        # Dimensions: history, policy, response mapping, task key, test example.
        marks = (pred == target).sum(axis=-1)
        where = root / (m + "-reference-counts.json.gz")
        r.save_or_compare(where, seal.packed(marks.tolist()), True)
        print("Reference counts", m, marks.shape)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=r.LOCAL)
    release(p.parse_args().root)
