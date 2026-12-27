"""Personalization control tests with artificial data only."""

import json
from types import SimpleNamespace
import unittest

import numpy as np
from hive.heads import Heads
from hive.play import session
from hive.workbench import Workbench, fork


class WorkbenchTests(unittest.TestCase):
    def setUp(self):
        self.x = np.eye(20, dtype=np.float32)
        self.main = Heads(SimpleNamespace(prototypes=self.x.copy()), guard=True)
        self.work = Workbench(self.main)

    def accept(self, x):
        self.work.current.begin(x)
        self.work.checkpoint()
        self.work.current.finish([True])

    def test_snapshot_exact_undo_without_losing_warm_start(self):
        self.accept(self.x[:1])
        self.work.command(":fork", "test")
        child = self.work.current
        self.assertIs(child.parent, self.main.parent)
        self.accept(self.x[:1] + self.x[1:2] * 0.9)
        self.assertEqual(child.tools["planning"].counts[0], 2)
        self.assertEqual(self.main.tools["planning"].counts[0], 1)
        self.work.command(":undo")
        self.assertEqual(self.work.current.describe(), self.main.describe())
        np.testing.assert_equal(
            self.work.current.tools["planning"].sums, self.main.tools["planning"].sums
        )

    def test_two_answers_one_query_no_update(self):
        self.work.command(":fork", "demo")
        self.accept(self.x[:1] + self.x[1:2] * 0.92)
        v = self.x[:1] * 0.95 + self.x[1:2]
        a = self.work.compare(v)
        self.assertEqual(a, {"main": "reminder_update", "demo": "reminder"})
        self.assertTrue(all(h.pending is None for h in self.work.copies.values()))
        self.work.command(":undo")
        self.assertEqual(len(set(self.work.compare(v).values())), 1)

    def test_bad_commands_and_capacity(self):
        for op, arg in [
            (":fork", "main"),
            (":fork", "../x"),
            (":use", "wrong"),
            (":drop", "main"),
            (":bad", ""),
        ]:
            with self.assertRaises(ValueError):
                self.work.command(op, arg)
        for i in range(5):
            self.work.command(":fork", "v" + str(i))
        with self.assertRaises(ValueError):
            self.work.command(":fork", "extra")
        with self.assertRaises(ValueError):
            self.work.command(":drop", "v4")
        self.work.command(":use", "main")
        self.work.command(":drop", "v4")
        self.assertEqual(len(self.work.copies), 5)
        self.work.release()
        self.assertEqual(list(self.work.copies), ["main"])

    def test_guards_and_busy(self):
        self.main.begin(self.x[-1:])
        with self.assertRaises(ValueError):
            fork(self.main)
        with self.assertRaises(ValueError):
            self.work.command(":reset")
        self.work.checkpoint()
        self.main.finish([True])
        self.assertFalse(self.work.backups)

    def test_live_protocol(self):
        lines = iter(
            [
                ":fork travel",
                "test",
                "y",
                ":copies",
                ":compare same",
                "test",
                "no",
                ":undo",
                ":state",
                ":use main",
                ":drop travel",
                ":quit",
            ]
        )
        messages = []
        calls = []

        def encode(request):
            calls.append(request)
            return self.x[:1]

        session(
            self.main, encode, "confirmed", None, [], read=lambda _: next(lines), show=messages.append
        )
        self.assertEqual(calls, ["test", "same", "test"])
        self.assertIn('{"main": "reminder", "travel": "reminder"}', messages)
        self.assertIn("Restored the previous row in travel.", messages)
        self.assertEqual(json.loads(messages[-3]), self.main.describe())
        self.assertIsNone(self.main.pending)

    def test_batch_does_not_interpret_commands(self):
        m = []
        session(
            self.main,
            lambda _: self.x[:1],
            "trust",
            None,
            [":fork alternate", ":quit"],
            show=m.append,
        )
        self.assertEqual(len(m), 2)
        self.assertTrue(all(json.loads(v)["answer"] == "reminder" for v in m))
