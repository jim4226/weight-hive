import unittest

import numpy as np

from hive.fastweights import Decoder, Features
from hive.online import Learner, Parent, POLICIES
from hive.online_data import GROUPS, LABELS
from hive.online_eval import stream


def fake():
    decoder = Decoder(np.eye(20, dtype=np.float32), 1e-6)
    y = np.arange(16) % 4
    req = Features(np.eye(32, dtype=np.float32)[:16],
                   np.eye(20, dtype=np.float32)[y])
    parent = Parent(decoder, np.ones(20), np.zeros((1,20)), np.eye(20))
    return parent, req, y


class OnlineTests(unittest.TestCase):
    def test_identity_no_writes_and_cold_router(self):
        parent, req, y = fake()
        for pol in POLICIES:
            obj = Learner(parent, pol)
            out = obj.begin(req)
            np.testing.assert_array_equal(out.answer, y)
            self.assertFalse(out.invoked.any())
            obj.finish(None if pol in ("self","frozen") else np.zeros(16,dtype=bool))
            self.assertEqual(len(obj.labels), 16 if pol=="self" else 0)
            self.assertTrue(np.array_equal(parent.prototypes, np.eye(20)))

    def test_slots_only_after_diverse_successes(self):
        parent, req, _ = fake()
        agent = Learner(parent)
        first = agent.begin(req)
        agent.finish(first.answer == 0)
        self.assertFalse(agent.tools)
        second = agent.begin(req)
        agent.finish(second.answer == 1)
        self.assertEqual(agent.births, {GROUPS[0]:32})
        before = agent.storage()
        self.assertTrue(agent.predict(req).invoked.all())
        self.assertEqual(before, agent.storage())
        inactive = Features(req.z[:4], np.eye(20)[16:])
        out = agent.predict(inactive)
        self.assertFalse(out.invoked.any())
        np.testing.assert_array_equal(out.answer, np.arange(16,20))
        for k in ["wrong", "nearest", "centroid", "routed_shared", "shared"]:
            self.assertFalse(agent.replay(k, inactive).invoked.any())
        self.assertEqual(before, agent.storage())

    def test_budget_guard_and_caller_immutability(self):
        parent, req, y = fake()
        agent = Learner(parent)
        with self.assertRaises(RuntimeError):
            agent.finish()
        answer = agent.begin(req)
        with self.assertRaises(RuntimeError):
            agent.begin(req)
        for bad in (None, y, (y == 1)[:7]):
            with self.assertRaises(ValueError):
                agent.finish(bad)
        answer.answer[:] = 2
        agent.finish(np.ones(len(y), dtype=bool))
        np.testing.assert_array_equal(agent.labels, y)
        self.assertEqual(agent.visits,16)
        for name in ["frozen","self"]:
            other = Learner(parent,name)
            other.begin(req)
            with self.assertRaises(ValueError):
                other.finish(y==0)
        with self.assertRaises(ValueError):
            agent.begin(req.select([]))

    def test_no_learning_from_evaluation(self):
        parent, req, y = fake()
        agent = Learner(parent)
        stream(agent, req, np.arange(16), y, 11)
        recorded = agent.tools[GROUPS[0]].right.copy()
        for _ in range(4):
            decision = agent.predict(req)
            np.testing.assert_array_equal(decision.caller, agent.replay("centroid",req).answer)
        np.testing.assert_array_equal(recorded,agent.tools[GROUPS[0]].right)
        self.assertEqual(agent.visits,16)

    def test_shifted_prior_and_data_splits(self):
        from hive.intent_data import INTENTS, prompt
        self.assertFalse(set(LABELS).intersection(INTENTS))
        self.assertIn("A. reminder",prompt("ok",0,LABELS))
        self.assertIn("A. book flight",prompt("ok"))
        p, req, _ = fake()
        with self.assertRaises(ValueError):
            Parent.create(p.model,p.gamma,req)
        a = np.eye(20)
        anchors = Features(np.zeros((140,32)), np.vstack((a,np.repeat(a,6,axis=0))))
        parent = Parent.create(p.model,p.gamma,anchors)
        np.testing.assert_array_equal(parent.prototypes.argmax(1), np.arange(20))
