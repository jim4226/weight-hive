import unittest

import numpy as np

from hive.compare import unit
from hive.coverage import Nearest, POLICIES, summarize
from hive.fastweights import Decoder
from hive.head_eval import update
from hive.heads import Heads
from hive.intent_data import INTENTS, SEEDS
from hive.menus import partition
from hive.online import Parent
from hive.online_data import LABELS


class TestScope(unittest.TestCase):
    def setUp(self):
        x = np.eye(20, dtype=np.float32)
        self.parent = Parent(Decoder(x,1e-6),np.ones(20),np.zeros((1,20)),x)
        self.v = unit(x[16:17]*1.1+x[0:1])

    def test_never_write_on_blocked_calls(self):
        # A strong edit would switch a frozen control prediction into group 0.
        bank = Heads(self.parent,guard=True)
        bank._write(self.v,np.array([0]))
        self.assertEqual(bank.scores(self.v).argmax(),0)
        self.assertEqual(bank.predict(self.v)[0],16)
        for mode in ("trust","confirmed","shuffled"):
            prior = bank.describe()
            pred = update(bank,self.v,np.array([16]),mode)
            self.assertEqual(pred[0],16)
            self.assertEqual(bank.describe(),prior)
        bank.guard=False
        self.assertEqual(bank.predict(self.v)[0],0)
        self.assertEqual(bank.begin(self.v)[0],0)
        bank.finish([False])
        self.assertEqual(bank.describe(),prior)

    def test_memory_receives_only_issued_successes(self):
        mem = Nearest(self.parent)
        x = np.eye(20,dtype=np.float32)
        emitted = mem.predict(x)
        mem.add(x,emitted,emitted%2 == 0)
        np.testing.assert_array_equal(mem.y,np.arange(0,16,2))
        self.assertEqual(mem.predict(self.v)[0],16)
        with self.assertRaises(ValueError):
            mem.add(x,emitted,emitted)

    def test_numeric_slots_describe_actual_labels(self):
        labels = [f"label-{i}" for i in range(20)]
        groups = [f"group-{i}" for i in range(4)]
        bank = Heads(self.parent, labels=labels, groups=groups)
        self.assertEqual(list(bank.describe()["group-1"]), labels[4:8])
        self.assertEqual(bank.call("group-0", self.v)[0], 0)
        with self.assertRaises(ValueError):
            Heads(self.parent, groups=["repeat"]*4)

    def test_partition_is_disjoint_and_permutation_invariant(self):
        names = list(INTENTS) + list(LABELS) + [str(i) for i in range(110)]
        a = partition(names)
        self.assertEqual(a,partition(reversed(names)))
        self.assertEqual(len(a),5)
        all_used = {name for menu in a for name in menu}
        self.assertEqual(len(all_used),100)
        self.assertFalse(all_used & (set(INTENTS)|set(LABELS)))
        with self.assertRaises(ValueError):
            partition(names[:-1])

    def test_each_menu_counts_once(self):
        rows = [dict(menu=i,seed=s,support=384,method=m,total=100,control_total=100,
                     unique_total=100,unique_correct=50,control_correct=60,
                     correct=80 if m=="confirmed" and i<5 else 50)
                for i in range(1,6) for s in SEEDS for m in (*POLICIES,"bypass")]
        report = summarize(rows,384)
        self.assertEqual(report["differences"]["trust"]["wins"],4)
        self.assertTrue(report["criterion"])
        self.assertAlmostEqual(report["accuracy"]["confirmed"],.74)
        with self.assertRaises(ValueError):
            summarize(rows[:-1],384)
