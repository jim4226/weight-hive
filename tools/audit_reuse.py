"""Check the four attention-reuse paths against the original sixteen requests."""

from fractions import Fraction
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

if __package__:
    from . import audit_blind_timing as timing
else:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import audit_blind_timing as timing

source = timing.source
fields, items, same, real = source.fields, source.items, source.same, source.real
require = source.require
ARCHIVE = {
    "reuse_lock.json": "3c5071b60b1d64e13a0caea97b6aeaf8f831487d87acb6c765e41861cbad53c2",
    "reuse.json": "7dd4724d56a35d595ef309513d958f0a0f8de4d6cf7fa457007d6e2b61df0bfa",
}
FILES = ("blind/reuse.py", "blind/reuse.md", "blind/speed.py")
MATCHES = {"cached_text": "text", "cached_blind_text": "blind_text"}
REQUESTS, ROUNDS, TARGETS = 16, 3, 1536
# 24 layers, keys and values, two KV heads, 256 positions, width 64, float32.
CACHE_BYTES = 24 * 2 * 2 * 256 * 64 * 4
TOLERANCE = 1e-4


def read(path, pin):
    raw = path.read_bytes()
    stamp = sha256(raw).hexdigest()
    require(pin is None or stamp == pin, path.name + " fingerprint")
    return stamp, json.loads(raw, object_pairs_hook=source.old.unique)


def protocol(lock, prior_timing):
    return dict(
        files={k: sha256((source.ROOT / k).read_bytes()).hexdigest() for k in FILES},
        old_lock=lock,
        timing=prior_timing,
        local=lock,
        rounds=ROUNDS,
        pairs=4,
        seed=510416,
    )


def positive(x, name):
    require(type(x) is int and x > 0, "Expected positive integer " + name)
    return x


def check_times(method, device):
    times = items(method["round_ns"], ROUNDS, "Timed rounds")
    for ns in times:
        require(positive(ns, "round_ns") >= REQUESTS, "Insufficient time for 16 requests")
    p50 = real(method["p50_ns"], "Request median", 1.0, max(times))
    # The median of 48 integer timings averages positions 24 and 25. At
    # least 24 samples must reach ceil(p50), including sample 25 itself.
    high = math.ceil(p50)
    require(
        (2 * p50).is_integer()
        and 23 + 2 * p50 + 23 * high <= sum(times)
        and sum(min(REQUESTS, ns // high) for ns in times) >= 24,
        "Impossible request median",
    )
    if device == "cuda":
        # The full 96-position, float32 vocabulary readout alone needs this much.
        require(
            positive(method["peak_extra_bytes"], "CUDA bytes") >= 96 * 151665 * 4,
            "Peak smaller than one readout",
        )
    else:
        same(method["peak_extra_bytes"], None, "CPU memory counter")


def check(benchmark, summary, prior):
    fields(
        benchmark,
        "device torch seed pairs rounds requests targets warmups_per_method_per_pair "
        "setup methods checks preview_disagreements",
        "Reuse benchmark",
    )
    expected = dict(
        seed=510416,
        pairs=4,
        rounds=ROUNDS,
        requests=REQUESTS,
        targets=TARGETS,
        warmups_per_method_per_pair=1,
        device=summary["device"],
        torch=summary["torch"],
    )
    for run in (benchmark, prior):
        same({k: run[k] for k in expected}, expected, "Pair selection or runtime")
    setup = items(benchmark["setup"], 4, "Enrollments")
    for i, row in enumerate(setup):
        fields(
            row,
            "store_text_ns profile_ns cache_ns text_bytes profile_bytes cache_bytes "
            "cache_unchanged",
            "Setup",
        )
        for k in ("store_text_ns", "profile_ns", "cache_ns"):
            positive(row[k], k)
        size = summary["storage"][i]["features"]
        same(
            [row["text_bytes"], row["profile_bytes"], row["cache_bytes"], row["cache_unchanged"]],
            [256 * 8, size, CACHE_BYTES, True],
            "Enrollment storage or immutability",
        )
        same(prior["setup"][i]["bytes"]["features"], size, "Earlier enrollment profile")

    same(
        benchmark["preview_disagreements"],
        dict(blind_text=0, cached_blind_text=0),
        "Independent preview decisions",
    )
    checks, methods = benchmark["checks"], benchmark["methods"]
    fields(methods, (*MATCHES, *MATCHES.values()), "Timed routes")
    fields(checks, (*MATCHES, "repeats"), "Agreement checks")
    for key, row in checks.items():
        n = REQUESTS * len(methods) * (ROUNDS - 1) if key == "repeats" else REQUESTS
        peak = real(row["max_abs_loss"], key + " peak loss", 0.0, TOLERANCE)
        same(
            row,
            dict(
                requests=n,
                decision_disagreements=0,
                probe_disagreements=0,
                winner_disagreements=0,
                max_abs_loss=peak,
            ),
            key + " agreement",
        )

    requests = [q for group in summary["records"][:4] for q in group]
    same(len(requests), REQUESTS, "Reference count")
    per_enrollment = Fraction(sum(row["cache_ns"] for row in setup), 4)
    for cached, original in MATCHES.items():
        blind = original == "blind_text"
        calls = [q["votes"]["text_gate"] if blind else True for q in requests]
        scores = [
            q["scores"]["text" if use else "leave"] for q, use in zip(requests, calls, strict=True)
        ]
        expected = dict(
            calls=sum(calls), probes=REQUESTS if blind else 0, correct=sum(v[1] for v in scores)
        )
        previous = prior["methods"][original]
        same({k: previous[k] for k in expected}, expected, "Previous text outcomes")
        for name in (original, cached):
            method = methods[name]
            extra = " break_even_requests" if name == cached else ""
            fields(
                method,
                "round_ns p50_ns calls probes correct nll_sum peak_extra_bytes" + extra,
                name,
            )
            check_times(method, benchmark["device"])
            same({k: method[k] for k in expected}, expected, name + " first round")
            total = real(method["nll_sum"], name + " total loss")
            for reference in (math.fsum(v[0] for v in scores), previous["nll_sum"]):
                require(abs(total - reference) / TARGETS <= TOLERANCE, name + " reference loss")
        gap = abs(methods[original]["nll_sum"] - methods[cached]["nll_sum"])
        require(
            gap <= TARGETS * checks[cached]["max_abs_loss"] + 1e-9,
            cached + " total loss contradicts peak difference",
        )
        saved = sum(methods[original]["round_ns"]) - sum(methods[cached]["round_ns"])
        per_request = Fraction(saved, REQUESTS * ROUNDS)
        threshold = math.ceil(per_enrollment / per_request) if saved > 0 else None
        same(methods[cached]["break_even_requests"], threshold, cached + " break-even")
    return benchmark


def verify(folder=source.RESULTS):
    pins, _, summary = source.verify(folder)
    prior_hash, previous = read(folder / "timing.json", timing.PIN)
    prior = timing.check(previous, summary)
    lock, plan = read(folder / "reuse_lock.json", ARCHIVE["reuse_lock.json"])
    same(plan, protocol(pins["lock.json"], prior_hash), "Reuse recipe or sources")
    _, data = read(folder / "reuse.json", ARCHIVE["reuse.json"])
    fields(data, "lock benchmark restored", "Reuse result")
    same([data["lock"], data["restored"]], [lock, True], "Recipe link or restoration")
    return check(data["benchmark"], summary, prior)


if __name__ == "__main__":
    try:
        result = verify()
    except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        sys.exit(f"Reuse audit failed. {exc}")
    print(f"Checked 16 requests per route and {CACHE_BYTES:,} attention bytes per enrollment.")
    for cached, original in MATCHES.items():
        replay, reuse = (result["methods"][k] for k in (original, cached))
        threshold = reuse["break_even_requests"]
        label = f"break-even at {threshold} requests" if threshold else "no measured saving"
        print(
            f"{original} median {replay['p50_ns'] / 1e6:.2f} ms, "
            f"cached {reuse['p50_ns'] / 1e6:.2f} ms, {label}."
        )
    print("Checked recorded timing bounds and arithmetic. No hardware measurements repeated.")
