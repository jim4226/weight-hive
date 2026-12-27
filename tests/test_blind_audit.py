"""Synthetic audit checks. No enrollment, article features or fitted parameters."""

from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools import audit_blind as audit


def calibration():
    scores = dict.fromkeys(audit.SCORES, 3.0)
    scores.update({"w0.003": 2.75, "w0.01": 2.875, "text": 2.875})

    def model(choice):
        cv = {k: dict(gain=0.2, calls=64) for k in audit.RULES}
        cv.update(leave=dict(gain=0.0, calls=0), write=dict(gain=0.125, calls=128))
        cv[choice] = dict(gain=0.25, calls=32)
        grid = {
            k: [dict(cv[k], penalty=p) for p in (1.0, 10.0, 100.0, 1000.0)]
            for k in ("ridge", "full")
        }
        return dict(
            chosen=choice,
            fixed="write",
            cv=cv,
            grid=grid,
            penalties=dict(ridge=1000.0, full=1000.0),
            diagnostics=dict(rows=128, groups=32, fold_rows=[32] * 4, refit=deepcopy(cv)),
        )

    return dict(
        pairs=32,
        rows=128,
        scores=scores,
        tuned="w0.003",
        decisions=dict(weights=model("activation"), text=model("probe")),
    )


def records():
    # Four ownership bits per pair in the seeded order, low bit first.
    order = "69a69553c55c6a363ccc53a96a35a3a6663366ca65566a66c6cc36a9cc5c93caaa6a3c5c5c369"
    groups = []
    for nibble in order:
        pair = []
        seen = {True: 0, False: 0}
        for i in range(4):
            own = bool(int(nibble, 16) & (1 << i))
            second = bool(seen[own])
            seen[own] += 1
            votes = dict(
                activation=own,
                chosen=own,
                lexical=second,
                probe=not second,
                ridge=False,
                full=True,
                text_gate=not own,
            )
            scores = {k: [288.0, 48, 0, 0] for k in audit.SCORES}
            gain = (96, 48)[second] if own else (-48, 24)[second]
            scores["w0.01"] = [288.0 - gain, 52, 6, 2] if gain > 0 else [336.0, 46, 1, 3]
            scores["text"] = [192.0 if own else 312.0, 50, 2, 0]
            scores["w0.003"] = [264.0, 49, 2, 1]
            scores["cache"] = [268.0, 49, 1, 0]
            pair.append(dict(returning=own, votes=votes, scores=scores))
        groups.append(pair)
    return groups


def example():
    # These pairs have identical outcomes in different orders. Every bootstrap
    # draw has the same means, so the public endpoints need no random generator.
    rows = records()
    methods, calls = audit.replay(rows, calibration())
    result = {}
    for key, entries in methods.items():
        result[key] = {"overall": audit.average(entries)}
        for role, label in ((True, "returning"), (False, "unfamiliar")):
            result[key][label] = audit.average(
                [x for x, owner in zip(entries, calls["known"], strict=True) if owner == role]
            )
    use = {
        k: audit.usefulness(
            methods["leave"], methods["text" if k == "text_gate" else "write"], mask, calls["known"]
        )
        for k, mask in calls.items()
    }
    contrasts = {}
    for key, (a, b) in audit.CONTRASTS.items():
        r, u, n = [
            result[b][s]["nats"] - result[a][s]["nats"]
            for s in ("returning", "unfamiliar", "overall")
        ]
        acc = result[a]["overall"]["accuracy"] - result[b]["overall"]["accuracy"]
        cross = u / (u - r) if r != u and r * u <= 0 and b != "random" else None
        contrasts[key] = dict(
            returning=r,
            unfamiliar=u,
            break_even=cross,
            nats=dict(gain=n, low=n, high=n),
            accuracy=dict(gain=acc, low=acc, high=acc),
        )
    storage = [dict(text=2048, delta=4423680, memory=689664, features=67072) for _ in rows]
    return dict(
        pairs=77,
        requests=308,
        targets=29568,
        seed=510414,
        draws=10000,
        device="cpu",
        torch="example",
        lock="a" * 64,
        storage=storage,
        records=rows,
        methods=result,
        comparisons=contrasts,
        use=use,
    )


class BlindAuditTests(unittest.TestCase):
    def rejects(self, check, obj, changes):
        for path, value in changes:
            with self.subTest(path=path), self.assertRaises(ValueError):
                copy = deepcopy(obj)
                target = copy
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                check(copy)

    def test_calibration_and_ties(self):
        data = calibration()
        audit.check_calibration(data)
        weights = ("decisions", "weights")
        self.rejects(
            audit.check_calibration,
            data,
            [
                (("tuned",), "w0.01"),
                (("scores", "leave"), 2.0),
                (weights + ("chosen",), "ridge"),
                (weights + ("fixed",), "leave"),
                (weights + ("penalties", "full"), 100.0),
                (weights + ("grid", "ridge", 0, "calls"), 63),
                (weights + ("diagnostics", "refit", "lexical", "gain"), -0.1),
                (("decisions", "text", "cv", "write", "gain"), 0.01),
            ],
        )

    def test_calls_gains_owner_split_and_costs(self):
        report = example()
        audit.check_summary(report, "a" * 64, calibration())
        chosen = report["use"]["chosen"]
        self.assertEqual((chosen["calls"], chosen["returning_calls"]), (154, 154))
        self.assertEqual((chosen["helped"], chosen["missed"], chosen["avoided"]), (154, 77, 77))
        self.assertEqual(chosen["gains"], 0.375)
        self.assertEqual(report["use"]["text_gate"]["harmed"], 154)
        self.assertEqual(report["methods"]["chosen"]["unfamiliar"]["nats"], 3.0)
        self.assertEqual(report["methods"]["random"]["overall"]["nats"], 2.84375)
        self.assertEqual(report["methods"]["chosen"]["overall"]["correct"], 308 * 50)
        primary = report["comparisons"]["chosen_over_fixed"]
        self.assertEqual(primary["nats"]["gain"], 0.0625)
        self.assertEqual(primary["break_even"], 1.0)

    def test_fixed_leave_and_degenerate_threshold(self):
        plan = calibration()
        plan["scores"]["w0.01"] = 3.125
        rules = plan["decisions"]["weights"]
        rules["fixed"] = "leave"
        for scores in (rules["cv"], rules["diagnostics"]["refit"]):
            scores["write"]["gain"] = -0.125
        rules["diagnostics"]["refit"]["lexical"] = dict(gain=0.0, calls=0)
        audit.check_calibration(plan)
        rows = records()
        with self.assertRaisesRegex(ValueError, "Constant threshold"):
            audit.replay(rows, plan)
        for pair in rows:
            for q in pair:
                q["votes"]["lexical"] = False
        methods, calls = audit.replay(rows, plan)
        self.assertFalse(any(calls["fixed"]))
        self.assertEqual(methods["fixed"], methods["leave"])

    def test_tampered_requests_and_aggregate_claims(self):
        report = example()
        q = ("records", 0, 0)
        main = ("comparisons", "chosen_over_fixed")
        self.rejects(
            lambda r: audit.check_summary(r, "a" * 64, calibration()),
            report,
            [
                (("targets",), 29569),
                (("storage", 1, "delta"), 4423684),
                (("storage", 0, "features"), 67073),
                (q + ("votes", "chosen"), True),
                (q + ("votes", "full"), 1),
                (q + ("scores", "cache", 0), 350.0),
                (q + ("scores", "text", 2), 49),
                (q + ("scores", "leave", 0), float("nan")),
                (("use", "chosen", "calls"), 155),
                (("use", "text_gate", "costs"), 0.0),
                (("methods", "random", "overall", "correct"), 15000.0),
                (("methods", "lookup", "returning", "nats"), 3.0),
                (("methods", "cache", "unfamiliar", "correct"), 0.0),
                (main + ("nats", "gain"), -0.0625),
                (main + ("accuracy", "high"), 0.5),
                (main + ("break_even",), 0.3),
                (("comparisons", "chosen_over_random", "break_even"), 0.5),
            ],
        )
        pair = report["records"][0]
        pair[0], pair[1] = pair[1], pair[0]
        with self.assertRaisesRegex(ValueError, "request order"):
            audit.check_summary(report, "a" * 64, calibration())

    def test_pins_without_files(self):
        folder = Path("virtual")
        plan = dict(
            inputs=audit.fingerprint(),
            model_sha="1" * 64,
            old_lock=audit.old.ARCHIVE["lock.json"],
            calibration=calibration(),
        )
        self.rejects(
            audit.check_lock,
            plan,
            [
                (("inputs", "order"), 510415),
                (("inputs", "files", "blind/gate.py"), "f" * 64),
                (("inputs", "prior_fit"), "e" * 64),
                (("model_sha",), "invalid"),
            ],
        )
        lock = json.dumps(plan).encode()
        report = dict(example(), lock=sha256(lock).hexdigest())
        raw = {"lock.json": lock, "summary.json": json.dumps(report).encode()}
        read = Path.read_bytes
        with (
            patch.object(
                Path, "read_bytes", lambda p: raw[p.name] if p.parent == folder else read(p)
            ),
            patch.object(Path, "exists", return_value=True),
            patch.dict(audit.ARCHIVE, dict.fromkeys(raw)),
        ):
            hashes, *_ = audit.verify(folder, candidate=True)
            with self.assertRaises(ValueError):
                audit.verify(folder)
            audit.ARCHIVE.update(hashes)
            audit.verify(folder)
            raw["summary.json"] += b" "
            with self.assertRaisesRegex(ValueError, "changed"):
                audit.verify(folder, candidate=True)

    @unittest.skipUnless(find_spec("numpy"), "Optional draw replay requires NumPy")
    def test_independent_numpy_reference_and_random_rate(self):
        from blind.outcome import report

        sample, data = example(), calibration()
        for i, pair in enumerate(sample["records"]):
            for row in pair[: i % 5]:
                row["votes"]["activation"] = row["votes"]["chosen"] = i % 3 == 0
        sample.update(report(sample["records"], data))
        audit.check_summary(sample, "a" * 64, data)
        audit.exact_intervals(sample, data)
        random = sample["comparisons"]["chosen_over_random"]["nats"]
        random["low"] = 0.5 * (random["low"] + random["gain"])
        audit.check_summary(sample, "a" * 64, data)
        with self.assertRaisesRegex(ValueError, "bootstrap"):
            audit.exact_intervals(sample, data)


if __name__ == "__main__":
    unittest.main()
