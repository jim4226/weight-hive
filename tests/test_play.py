import json
import unittest

import numpy as np

from hive.fastweights import Decoder
from hive.heads import Heads
from hive.online import Parent
from hive.play import issue, observe, session


class ToolCalls(unittest.TestCase):
    def setUp(self):
        self.x = np.eye(20,dtype=np.float32)
        self.bank = Heads(Parent(Decoder(self.x,1e-6),np.ones(20),np.zeros((1,20)),self.x),
                          guard=True)

    def test_live_policy(self):
        record = issue(self.bank,self.x[9:10])
        self.assertEqual(record["winner"],"kitchen")
        self.assertEqual(record["answer"],"ingredients_list")
        self.assertEqual(len(record["consulted"]),4)
        self.assertEqual(observe(self.bank,"confirmed","y"),"updated")
        record = issue(self.bank,self.x[17:18])
        self.assertTrue(record["protected"])
        self.assertFalse(record["consulted"])
        self.assertNotEqual(observe(self.bank,"trust","y"),"updated")
        self.assertEqual(self.bank.describe()["kitchen"]["ingredients_list"],1)
        self.assertIsNone(self.bank.pending)

    def test_single_tool_inspection(self):
        report = issue(self.bank,self.x[:1],"vehicle")
        self.assertEqual(report["consulted"],["vehicle"])
        self.assertEqual(report["winner"],"vehicle")
        self.assertIsNone(self.bank.pending)

    def test_batch_query_read_only(self):
        answer = []
        session(self.bank,lambda _:self.x[:1],"trust",None,["hello","hi"],show=answer.append)
        self.assertEqual(json.loads(answer[0])["winner"],"planning")
        self.assertEqual(self.bank.describe()["planning"]["reminder"],0)
        self.assertIsNone(self.bank.pending)

    def test_interactive_reject_and_reset(self):
        items = iter(["one","no","two","yes",":state",":reset",":quit"])
        messages=[]
        session(self.bank,lambda _:self.x[12:13],"confirmed",None,[],
                read=lambda _:next(items),show=messages.append)
        self.assertIn("discarded",messages)
        self.assertIn("updated",messages)
        self.assertEqual(json.loads(messages[-2])["navigation"]["distance"],1)
        self.assertEqual(self.bank.describe()["navigation"]["distance"],0)
