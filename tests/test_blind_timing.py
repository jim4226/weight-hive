"""Small coherent timing record, with deliberate integrity violations."""

from copy import deepcopy
import unittest
from tools import audit_blind_timing as t


def example():
    meta = dict(device="cuda", lock="a" * 64, torch="fixture")

    def row(i):
        return dict(
            scores=dict(
                leave=[220.0, 40, 0, 0], text=[199.0, 42, 4, 2], **{"w0.01": [210.0, 41, 3, 2]}
            ),
            votes=dict(chosen=i < 2, text_gate=i < 3),
        )

    saved = dict(
        **meta,
        records=[[row(i) for i in range(4)] for _ in range(4)],
        storage=[dict(delta=195) for _ in range(4)],
    )
    setup = [
        dict(
            restored=True,
            changed_weights=124,
            store_text_ns=2,
            enroll_ns=5,
            install_ns=4,
            restore_ns=2,
            bytes=dict(delta=195, dense=896 * 4864 * 4),
        )
        for _ in range(4)
    ]
    checks = {
        k: dict(winner_disagreements=0, decision_disagreements=0, max_abs_loss=0.00005)
        for k in ("write", "blind", "blind_text", "repeats")
    }
    methods = {}
    for mode in t.ROUTES:
        nt = dict(text=16, blind_text=12).get(mode, 0)
        nw = dict(blind=8, write=16, factorized=16).get(mode, 0)
        methods[mode] = dict(
            peak_extra_bytes=42,
            round_ns=[1600, 1380, 1470],
            p50_ns=93.0,
            correct=640 + nt * 2 + nw,
            nll_sum=3520.0 - 21 * nt - 10 * nw,
            probes=16 if mode == "blind_text" else 0,
            calls=0 if mode == "write" else nt + nw,
        )
    return dict(
        **meta,
        benchmark=dict(
            **meta,
            setup=setup,
            checks=checks,
            methods=methods,
            seed=510416,
            pairs=4,
            requests=16,
            targets=1536,
            rounds=3,
            warmups_per_method_per_pair=1,
        ),
    ), saved


class TestLiveTimingAudit(unittest.TestCase):
    def test_six_paths(self):
        data, summary = example()
        self.assertIs(t.check(data, summary), data["benchmark"])

    def test_tampering(self):
        data, summary = example()
        for key, value in (
            ("calls", 16),
            ("probes", 12),
            ("correct", 639),
            ("p50_ns", 90000),
            ("nll_sum", 0.0),
        ):
            mod = deepcopy(data)
            mod["benchmark"]["methods"]["blind_text"][key] = value
            with self.assertRaises(ValueError):
                t.check(mod, summary)
        data["benchmark"]["setup"][0]["restored"] = False
        with self.assertRaises(ValueError):
            t.check(data, summary)
