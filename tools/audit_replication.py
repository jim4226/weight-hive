"""Check the public MASSIVE replication from the recorded decisions, without a model.

Run python -I -S -O tools/audit_replication.py. This can verify which observations
qualified for each update, but cannot recover embeddings or validate text matches.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

SEEDS = (11, 23, 37, 53, 71)
MEMORY = ("open", "blend", "top3")
LIVE = ("frozen", "trust", "confirmed") + MEMORY
METHODS = LIVE + tuple("logged_" + p for p in MEMORY)
BLOCK, COUNT, ACTIVE = 32, 384, 16
ROW_BYTES = 4 * (896 + 1)  # vector plus int32 label, or sum plus uint32 count
MODEL = "7ae557604adf67be50417f59c2c2f167def9a775"
SOURCE = "c70f75c6a543a26e249ec383df67733ad9b1066f6c0406c2e04a3f03356e407e"

# Fixed by the source split and protocol, independent of the predictions.
# Eligible and distinct sampled train counts, comma-joined label and ordered
# draw-ID hashes (seed order above), then test counts in menu order.
PLAN = {
    1: (1875, 1275, "18439d89649caf67973ce5ce2cbb7dd639225acebb63e48346a42c0a3d4edb49",
        "195452088150ca5d9360037beb54e9f0ceabf36ff43cde3cb773ecaa07d8191b",
        [21, 13, 43, 23, 3, 67, 22, 19, 20, 27, 0, 26, 72, 11, 63, 36, 39, 114, 18, 43]),
    2: (4443, 1621, "e4bb8aba96fa450cc001987088fc4cd221911e8aee53b4a049c67a8f3ca98271",
        "d85b580bf2ba8e026fa8ed17b2bc6a476f7e037ee14a8f4447346488fb6ee9b3",
        [25, 72, 36, 35, 156, 36, 141, 34, 126, 10, 41, 81, 41, 26, 209, 88, 51, 4, 15, 124]),
    3: (2218, 1343, "7f56c40dbdf5116671dddadcf7442bb5d22b7057460b58caf4769c5c7273bf0e",
        "d8d9a60305dc1014f3fa78ffdf538f2af05c81358a180a239ecd0c98b1f486a8",
        [52, 31, 32, 169, 21, 35, 57, 39, 1, 15, 35, 12, 6, 26, 6, 25, 176, 35, 119, 51]),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(items):
    return hashlib.sha256(",".join(map(str, items)).encode()).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def compare(actual, expected, name):
    if type(expected) is dict:
        require(type(actual) is dict and actual.keys() == expected.keys(), f"{name} fields differ")
        for k, value in expected.items():
            compare(actual[k], value, f"{name}.{k}")
    elif type(expected) is list:
        require(type(actual) is list and len(actual) == len(expected), f"{name} length differs")
        for i, value in enumerate(expected):
            compare(actual[i], value, f"{name}[{i}]")
    else:
        if type(expected) is float:
            ok = type(actual) in (float, int) and math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0)
        else:
            ok = type(actual) is type(expected) and actual == expected
        require(ok, f"{name} expected {expected!r}, got {actual!r}")


def table(folder, name, columns):
    batches = defaultdict(list)
    fields = ("menu", "seed") + columns
    with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, [])
        require(len(header) == len(fields) and set(header) == set(fields), f"{name} columns differ")
        for line, values in enumerate(reader, 2):
            require(len(values) == len(header), f"{name} line {line} field count")
            row = {}
            for k, v in zip(header, values):
                if k != "method":
                    require(v.isascii() and v.isdecimal(), f"{name} line {line} invalid {k}")
                    v = int(v)
                row[k] = v
            batches[row["menu"], row["seed"]].append(row)
    require(set(batches) == set(product(PLAN, SEEDS)), f"{name} missing or extra draw")
    return batches


def check_answers(rows, method, prior, where):
    # An unchanged class cannot overtake another unchanged class. Open nearest
    # can only increase scores, so any new winner must have a stored example.
    for r in rows:
        a, base = r[method], r["frozen"]
        require(a < 20, f"{where} invalid answer")
        if a != base:
            require(base < ACTIVE, f"{where} protected answer changed")
            require(a in prior or (base in prior and method not in ("open", "logged_open")),
                    f"{where} change unsupported by earlier blocks")


def evidence(train, test, memory, where):
    """Reconstruct retained stream positions, keeping feedback behind each block."""
    records = {r["method"]: r for r in memory}
    require(len(records) == len(memory) and records.keys() == set(METHODS), f"{where} memory rows")
    kept = {p: [] for p in LIVE}
    classes = {p: set() for p in LIVE}
    hits = Counter()
    for start in range(0, COUNT, BLOCK):
        block = train[start:start+BLOCK]
        for p in LIVE:
            check_answers(block, p, classes[p], f"{where} {p} block {start // BLOCK + 1}")
            for r in block:
                a = r[p]
                correct = a == r["target"]
                hits[p] += correct
                if p != "frozen" and a < ACTIVE and (p == "trust" or correct):
                    kept[p].append(r["position"])
                    classes[p].add(a)

    for p in METHODS:
        source = p if p in LIVE else "confirmed"
        check_answers(test, p, classes[source], f"{where} {p} test")
        count = len(kept[source])
        slots = 0 if p == "frozen" else ACTIVE if p in ("confirmed", "trust") else count
        stats = dict(train_hits=hits[source], retained=count, kept_classes=len(classes[source]),
                     emitted_classes=len({r[p] for r in test if r[p] < ACTIVE}),
                     extra_bytes=slots * ROW_BYTES)
        for k, value in stats.items():
            compare(records[p][k], value, f"{where} {p}.{k}")
        if p in MEMORY and kept[p] == kept["confirmed"]:
            require(all(r[p] == r["logged_" + p] for r in test), f"{where} {p} identical evidence")


def summarize(rows):
    active = [r for r in rows if r["target"] < ACTIVE]
    control = [r for r in rows if r["target"] >= ACTIVE]
    clean = [r for r in active if not r["seen"] and not r["generated"]]
    require(clean, "No overlap-free active rows")
    # Each represented label gets one vote in each draw, including rare ones.
    def group(r):
        return r["menu"], r["seed"], r["target"]

    totals = Counter(map(group, active))
    scores = {}
    for p in METHODS:
        right = Counter(group(r) for r in active if r[p] == r["target"])
        rates = {k: right[k] / n for k, n in totals.items()}

        def accuracy(batch):
            return sum(r[p] == r["target"] for r in batch) / len(batch)

        scores[p] = dict(macro=fmean(rates.values()),
                         per_menu=[fmean(v for k, v in rates.items() if k[0] == j) for j in PLAN],
                         active=accuracy(active), control=accuracy(control), clean=accuracy(clean),
                         fixed=sum(r[p] == r["target"] != r["frozen"] for r in active),
                         broken=sum(r[p] != r["target"] == r["frozen"] for r in active))

    differences = {}
    lead = scores["confirmed"]
    for p, other in scores.items():
        if p == "confirmed":
            continue
        gap = lead["macro"] - other["macro"]
        menus = [lead["per_menu"][i] - other["per_menu"][i] for i in range(3)]
        differences[p] = dict(delta=gap, by_menu=menus, passed=gap >= .02-1e-12 and min(menus) > 1e-12)
    return dict(scores=scores, differences=differences,
                feedback=all(differences[p]["passed"] for p in ("frozen", "trust")),
                retrieval=all(differences[p]["passed"] for p in METHODS if p not in LIVE[:3]),
                active_classes=len(totals) // len(SEEDS), unique_active=len(active) // len(SEEDS),
                unique_control=len(control) // len(SEEDS), excluded_records=len(active) - len(clean))


def verify_collector(root, streams, tests):
    folder = root / "collector"
    methods = ("frozen", "confirmed") + MEMORY
    data = json.loads((folder / "summary.json").read_bytes(), object_pairs_hook=unique)
    out = table(folder, "predictions", ("row", "target") + methods)
    draws = []
    totals, hits = Counter(), {k:Counter() for k in methods}
    for j, seed in product(PLAN, SEEDS):
        guess = [r["target"] for r in streams[j, seed] if r["target"]==r["frozen"]]
        extra = dict(frozen=0,confirmed=ACTIVE*ROW_BYTES,**{k:len(guess)*ROW_BYTES for k in MEMORY})
        draws.append(dict(menu=j,seed=seed,retained=len(guess),kept_classes=len(set(guess)),extra_bytes=extra))
        for r,t in zip(out[j,seed],tests[j,seed],strict=True):
            require(all(r[k]==t[k] for k in ("row","target","frozen")),"Different test query in collector")
            item = (j,r["target"])
            totals[item]+=1
            for k in methods:
                require(r[k]<20 and (r["frozen"]<ACTIVE or r[k]==r["frozen"]),"Invalid collector choice")
                hits[k][item]+=int(r[k]==r["target"])
    compare(data["draws"],draws,"collector.draws")
    active=[label for label in totals if label[1]<ACTIVE]
    controls=[label for label in totals if label[1]>=ACTIVE]
    n_active=sum(totals[c] for c in active)
    n_control=sum(totals[c] for c in controls)
    scores={}
    for k,h in hits.items():
        balanced={c:h[c]/totals[c] for c in active}
        scores[k]=dict(macro=fmean(balanced.values()),
                       per_menu=[fmean(v for c,v in balanced.items() if c[0]==j) for j in PLAN],
                       active=sum(h[c] for c in active)/n_active,
                       control=sum(h[c] for c in controls)/n_control,
                       mean_extra_bytes=fmean(row["extra_bytes"][k] for row in draws))
    summary=dict(collector="frozen",requests_per_draw=COUNT,active_classes=len(active),
                 unique_active=n_active//len(SEEDS),unique_control=n_control//len(SEEDS),scores=scores)
    compare(data["summary"],summary,"collector.summary")


def verify(root):
    folder = root / "replication"
    report = json.loads((folder / "summary.json").read_bytes(), object_pairs_hook=unique)
    streams = table(folder, "streams", ("position", "row", "target") + LIVE)
    tests = table(folder, "predictions", ("row", "target", "seen", "generated") + METHODS)
    memory = table(folder, "memory", ("method", "train_hits", "retained", "kept_classes",
                                      "emitted_classes", "extra_bytes"))
    require(len(report["menus"]) == 3, "Expected exactly three menus")
    labels = set()
    for j, (pool, used, names_hash, draws_hash, frequencies) in PLAN.items():
        meta = report["menus"][j-1]
        require(meta["menu"] == j and meta["model"] == MODEL and meta["source"] == SOURCE,
                f"Menu {j} version differs")
        names = meta["labels"]
        require(len(names) == 20 and digest(names) == names_hash, f"Menu {j} label order")
        labels.update(names)
        passes = [(r["tag"], r["rows"]) for r in meta["passes"]]
        require(passes == [("anchors", 140), ("train", used), ("test", sum(frequencies))]
                and meta["generator"]["seed"] == 407 and meta["generator"]["count"] == 120,
                f"Menu {j} encoding counts or generation settings")
        ids, seen, fixed = [], {}, {}
        for seed in SEEDS:
            where = f"Menu {j} seed {seed}"
            train, test = streams[j, seed], tests[j, seed]
            require([r["position"] for r in train] == list(range(COUNT))
                    and len({r["row"] for r in train}) == COUNT, f"{where} invalid training draw")
            for r in train:
                idx = r["row"]
                identity = r["target"], r["frozen"]
                require(idx < pool and r["target"] < ACTIVE and seen.setdefault(idx, identity) == identity,
                        f"{where} invalid or inconsistent training item")
                ids.append(idx)
            require([r["row"] for r in test] == list(range(sum(frequencies))), f"{where} test IDs")
            counts = Counter(r["target"] for r in test)
            require([counts[i] for i in range(20)] == frequencies, f"{where} test class frequencies")
            for r in test:
                identity = r["target"], r["frozen"], r["generated"]
                require(max(r["seen"], r["generated"]) <= 1 and
                        fixed.setdefault(r["row"], identity) == identity, f"{where} changed item or flag")
            evidence(train, test, memory[j, seed], where)
        require(len(seen) == used and digest(ids) == draws_hash, f"Menu {j} sampled IDs or order")
    require(len(labels) == 60, "Overlapping menus")
    result = summarize([r for batch in tests.values() for r in batch])
    compare(report["summary"], result, "summary")
    verify_collector(root, streams, tests)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    try:
        result = verify(parser.parse_args().results)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        parser.exit(1, f"Audit failed: {error}\n")
    print("Verified 15 streams, 180 blocks and the independent frozen collector. The 2,974 test rows across three menus each have five predictions per method.")
    print("Macro accuracy", {k: round(100 * v["macro"], 3) for k, v in result["scores"].items()})
    print("Feedback criterion", result["feedback"], "| Retrieval criterion", result["retrieval"])
