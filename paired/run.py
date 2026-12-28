"""Apply frozen one-word histories to paired, multi-token requests without answer keys."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from fieldtest import data as old_data
from fieldtest import engine
from fieldtest import run as old_run
from fieldtest.model import Learner, Readout
from fieldtest.run import write_once
from prospect import capture, pace, scale, tasks

from . import data
from .decode import ARMS, CAP, STOPS, VOCAB, Decoder

SRC = Path("paired")
PUBLIC = Path("results/paired")
OUT = Path("runs/paired")
LOCK = PUBLIC / "protocol.json"
SEAL = PUBLIC / "commitment.json"
ANCHORS = SRC / "anchors.json"
MODELS = old_run.MODELS
VERSION = "WH-paired-1"


def schedules(domain, old):
    """Only histories in which a domain was never practiced."""
    for f, s, order in engine.schedules():
        if domain not in old or old.index(domain) not in order:
            yield f, s, order


def tags(domain, old):
    return ["base"] + [
        f"{f}-{s}-{arm}" for f, s, _ in schedules(domain, old) for arm in ARMS
    ]


def anchors():
    """Before the follow-up, record hashes of the earlier first-token outputs."""
    old_run.require_seal()
    stamp = old_run.check()
    out = {}
    for key in MODELS:
        out[key] = {}
        for f, s, order in engine.schedules():
            result = old_run.load_prediction(key, stamp, f, s, order)
            for arm in ARMS:
                rows = result["policies"][arm]["new"]
                out[key][f"{f}-{s}-{arm}"] = tasks.hashed([a[-1] for a in rows])
    return tasks.serialize(out)


def protocol():
    raw = (old_run.PUBLIC / "release.json").read_bytes()
    if capture.sha(old_run.PUBLIC / "release.json") != (
        "e6a7a9a083309f12731945b17334ba199ee6db80bf4061b1676331271d8fe6f8"
    ):
        raise ValueError("Different one-word study")
    for fn, h in json.loads(raw)["files"].items():
        if capture.sha(Path(fn)) != h:
            raise ValueError("One-word study differs at " + fn)
    sources = sorted([*SRC.glob("*.py"), SRC / "plan.md", data.MANIFEST, ANCHORS])
    return tasks.serialize(
        {
            "version": VERSION,
            "prior": old_run.check(),
            "files": {p.as_posix(): capture.sha(p) for p in sources},
        }
    )


def check():
    if LOCK.read_bytes() != protocol():
        raise ValueError("Changed paired protocol")
    return capture.sha(LOCK)


def rebuild_state(learner, order, trace):
    """With no task key only a shared edit can change the next parent."""
    state = learner.initial
    for domain, step in zip(order, trace, strict=True):
        if step[1] not in (engine.KEEP, engine.FORK, engine.SHARE):
            raise ValueError("Unknown action")
        if step[1] == engine.SHARE:
            state = learner.fit(state, domain)
    return state


def recover(key, m, output):
    """Bind every final state to the recorded predictions on the old untouched panel."""
    practice = np.asarray(old_data.load("practice"), dtype=np.int64)
    train, tests = old_run.features(
        key, m, old_run.check(), old_data.load("inputs"), practice
    )
    hashes = json.loads(ANCHORS.read_bytes())[key]
    records = json.loads((old_run.PUBLIC / (key + ".json")).read_bytes())["records"]
    states = {"base": engine.empty(*m.weight.shape)}
    for (fold, seed, order), record in zip(engine.schedules(), records, strict=True):
        if [record[k] for k in ("fold", "seed", "order")] != [fold, seed, order]:
            raise ValueError("Wrong prior order")
        learner = Learner(
            output, None, {i: train[i] for i in order}, {i: practice[i] for i in order}
        )
        for arm in ARMS:
            state = rebuild_state(learner, order, record["policies"][arm]["trace"])
            tag = f"{fold}-{seed}-{arm}"
            answers = [
                old_run.pair(output, tests[d], state) for d in old_run.held_ids(fold)
            ]
            if tasks.hashed(np.transpose(answers, (1, 0, 2)).tolist()) != hashes[tag]:
                raise ValueError("Original panel outputs changed at " + tag)
            states[tag] = state
    if len(states) != 49 or set(hashes) != set(states) - {"base"}:
        raise ValueError("Incomplete reconstruction")
    print("Reproduced all 48 panel hashes for", key, flush=True)
    return states


def source(model, i):
    return OUT / model / f"domain-{i}.json"


def read(model, i, stamp, domain, old):
    raw = source(model, i).read_bytes()
    record = json.loads(raw)
    expected = {"model": model, "protocol": stamp, "domain": domain}
    if (
        tasks.serialize(record) != raw
        or set(record) != set(expected) | {"paths", "physical"}
        or any(record[k] != v for k, v in expected.items())
    ):
        raise ValueError("Wrong run for " + domain)
    ids = tags(domain, old)
    if set(record["paths"]) != set(ids) or set(record["physical"]) != set(ids[:4]):
        raise ValueError("Incomplete state list")
    for requests in record["paths"].values():
        if len(requests) != 32:
            raise ValueError("Wrong number of answers")
        for answer in requests:
            if (
                not 1 <= len(answer) <= CAP
                or any(type(k) is not int or not 0 <= k < VOCAB for k in answer)
                or any(k in STOPS for k in answer[:-1])
                or (len(answer) < CAP and answer[-1] not in STOPS)
            ):
                raise ValueError("Invalid token sequence")
    for tag, values in record["physical"].items():
        n, misses, replies = values
        if (
            any(type(x) is not int for x in values)
            or n != sum(map(len, record["paths"][tag][:4]))
            or not 0 <= replies <= min(4, misses) <= misses <= n
            or bool(replies) != bool(misses)
        ):
            raise ValueError("Inconsistent physical replay")
    return record


def predict(model, assets):
    stamp = check()
    old = old_data.metadata()["domains"]
    domains = data.metadata()["domains"]
    prompts = data.load("inputs")
    start = time.monotonic()
    loader = scale.start if model == "large" else capture.start
    m = loader(assets, "cuda")
    pace.throttle(m)
    with m.torch.inference_mode():
        output = Readout(m)
        bank = recover(model, m, output)
        for i, (name, items) in enumerate(zip(domains, prompts, strict=True)):
            target = source(model, i)
            if not target.exists():
                decoder = Decoder(m, output, items)
                ids = tags(name, old)
                paths = decoder.evaluate({tag: bank[tag] for tag in ids})
                physical = {
                    tag: decoder.installed(bank[tag], paths[tag]) for tag in ids[:4]
                }
                write_once(
                    target,
                    tasks.serialize(
                        {
                            "model": model,
                            "protocol": stamp,
                            "domain": name,
                            "paths": paths,
                            "physical": physical,
                        }
                    ),
                )
            read(model, i, stamp, name, old)
            m.restored()
            print(
                model,
                i + 1,
                "of",
                len(domains),
                round(time.monotonic() - start, 1),
                flush=True,
            )


def commitment():
    stamp = check()
    old = old_data.metadata()["domains"]
    domains = data.metadata()["domains"]
    files = {
        key: [
            tasks.hashed(read(key, i, stamp, name, old))
            for i, name in enumerate(domains)
        ]
        for key in MODELS
    }
    return tasks.serialize({"version": VERSION, "protocol": stamp, "files": files})


def require_seal():
    if commitment() != SEAL.read_bytes():
        raise ValueError("Published hashes differ from predictions")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("op", choices=("anchors", "register", "predict", "seal", "verify"))
    cli.add_argument("--model", choices=MODELS)
    cli.add_argument("--assets", type=Path, default=Path("assets"))
    args = cli.parse_args()
    if args.op == "anchors":
        write_once(ANCHORS, anchors())
    elif args.op == "register":
        write_once(LOCK, protocol())
        print("Protocol", check())
    elif args.op == "predict":
        if args.model is None:
            cli.error("--model is required")
        predict(args.model, args.assets)
    elif args.op == "seal":
        write_once(SEAL, commitment())
        print("Sealed", capture.sha(SEAL))
    else:
        require_seal()
        print("Verified both checkpoints under", check())


if __name__ == "__main__":
    main()
