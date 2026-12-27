import unittest

import numpy as np

from hive.compare import unit
from hive.fastweights import Decoder, Features
from hive.heads import Heads
from hive.head_eval import update
from hive.online import Learner, Parent
from hive.online_data import GROUPS


class TestHeads(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8)
        self.parent = Parent(Decoder(np.eye(20),1.e-6), np.ones(20,dtype=np.float32),
                             np.zeros((1,20)), np.eye(20,dtype=np.float32))
        self.heads = Heads(self.parent)

    def test_one_topic(self):
        v = self.parent.prototypes[8:12]
        np.testing.assert_array_equal(self.heads.call("kitchen",v),[8,9,10,11])
        self.assertTrue((self.heads.call("planning",v) < 4).all())
        with self.assertRaises(ValueError):
            self.heads.call("x",v)

    def test_update_scope_reset_and_readonly_feedback(self):
        x = np.eye(20,dtype=np.float32)
        x[:,3] += .2
        old = self.heads.scores(x)
        out = self.heads.begin(x)
        out[:] = 13  # A caller cannot modify the issued guesses.
        success = (np.arange(20) >= 12)
        success.flags.writeable = False
        self.heads.finish(success)
        new = self.heads.scores(x)
        self.assertTrue(np.array_equal(old[:,:12],new[:,:12]))
        self.assertTrue(np.array_equal(old[:,16:],new[:,16:]))
        self.assertFalse(np.array_equal(old[:,12:16],new[:,12:16]))
        np.testing.assert_array_equal(self.heads.tools["navigation"].counts,[1,1,1,1])
        self.assertIsNone(self.heads.pending)
        self.heads.reset()
        np.testing.assert_array_equal(self.heads.scores(x),old)

    def test_constant_storage_and_history_equivalence(self):
        reference = Learner(self.parent,"centroid")
        n = self.heads.nbytes
        self.assertEqual(n,4*4*(20+1)*4)
        for _ in range(12):
            x = self.rng.normal(size=(32,20)).astype(np.float32)
            f = Features(x,x)
            v = self.parent.embed(f)
            np.testing.assert_array_equal(reference.begin(f).answer,self.heads.begin(v))
            mask = self.rng.random(len(x)) > .3
            reference.finish(mask)
            self.heads.finish(mask)
            self.assertEqual(n,self.heads.nbytes)
            np.testing.assert_allclose(self.heads.scores(v),v@reference.prototypes.T,atol=2e-6)

    def test_privileged_reference_and_free_arm_separated(self):
        x = np.eye(20)[:4].copy()
        a = update(self.heads,x,None,"trust")
        np.testing.assert_array_equal(a,np.arange(4))
        update(self.heads,x,None,"frozen")
        update(self.heads,x,np.full(4,8),"labels")
        self.assertEqual(self.heads.tools[GROUPS[2]].counts[0],4)
        self.assertEqual(sum(self.heads.tools[GROUPS[0]].counts),4)

    def test_feedback_checks(self):
        with self.assertRaises(ValueError):
            self.heads.begin(np.empty((33,20)))
        with self.assertRaises(ValueError):
            self.heads.predict(np.array([[float("nan")]*20]))
        with self.assertRaises(RuntimeError):
            self.heads.finish([True])
        self.heads.begin(unit(np.ones((2,20))))
        with self.assertRaises(RuntimeError):
            self.heads.begin(np.ones((2,20)))
        for bad in ([1,1],[True],None):
            with self.assertRaises(ValueError):
                self.heads.finish(bad)
        self.heads.discard()
        self.assertIsNone(self.heads.pending)
