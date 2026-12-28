"""Commit each ungraded archive and its audit decisions before opening the exam."""

import argparse
import gzip
from hashlib import sha256
import json

import numpy as np

from . import design as d, lock, predict


SEAL = d.OUT / "commitment.json"


def packed(value):
    return gzip.compress(d.data(value), mtime=0)


def content(r):
    h = sha256()
    for k in ("rows", "shadows", "answers"):
        a = r[k]
        h.update(d.data([k, str(a.dtype), list(a.shape)]))
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def log_path(model):
    return d.OUT / (model + "-decisions.json.gz")


def read_log(model):
    return json.loads(gzip.decompress(log_path(model).read_bytes()))


def audit_model(model, write=False):
    stamp = predict.fingerprint(model)
    recs = []
    for k, _ in enumerate(d.runs()):
        r = predict.load(model, k, stamp)
        if not np.all(r["rows"][:, 0] == r["rows"][0, 0]):
            raise ValueError("Different first actions")
        recs.append(dict(sha256=content(r), rows=r["rows"].tolist(), shadows=r["shadows"].tolist()))
    if write and not log_path(model).exists():
        with log_path(model).open("xb") as f:
            f.write(packed(recs))
    if recs != read_log(model):
        raise ValueError("Commitment mismatch for " + model)
    return dict(stamp=stamp, digest=sha256(d.data(recs)).hexdigest(), histories=len(recs))


def check(write=False):
    stamp = lock.verify()
    evidence = {m: audit_model(m, write) for m in d.MODELS}
    report = d.data(dict(protocol=stamp, models=evidence))
    if write and not SEAL.exists():
        with SEAL.open("xb") as f:
            f.write(report)
    if report != SEAL.read_bytes():
        raise ValueError("The archived ungraded predictions do not match the published commitment")
    print("All initial predictions and interventions verified", d.digest(SEAL))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--register", action="store_true")
    check(p.parse_args().register)


if __name__ == "__main__":
    main()
