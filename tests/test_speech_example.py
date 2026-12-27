"""Offline speech example tests. Input and failure checks use only the standard library."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
import os
import sys
import unittest
from unittest.mock import Mock, patch

from forwarding import example


class InputTests(unittest.TestCase):
    def test_bounded_single_line(self):
        self.assertEqual(example.read_message(StringIO("  Caffè?  \r\n")), "Caffè?")
        for invalid in ("", " \n", "a\nb", "abc\n\n", "a\x00b", "x" * (example.LIMIT + 1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                example.read_message(StringIO(invalid))

    def test_arguments_cannot_echo_input(self):
        message = "The moon has two banks."
        for args in ([message], ["--locale", message]):
            err = StringIO()
            with (redirect_stderr(err), patch.object(example, "setup") as setup,
                  self.assertRaises(SystemExit)):
                example.main(args)
            setup.assert_not_called()
            self.assertNotIn(message, err.getvalue())

    def test_bad_provenance_stops_before_input_and_disables_network(self):
        with (patch.dict(os.environ), redirect_stderr(StringIO()), patch.object(sys, "stdin") as stdin,
              patch.object(example, "load_study", side_effect=ValueError("wrong lock"))):
            with self.assertRaises(SystemExit):
                example.main([])
            stdin.readline.assert_not_called()
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")

    def test_tokenizer_errors_and_warnings_do_not_echo_input(self):
        message = "Fictional bank in the cloud"
        out, err = StringIO(), StringIO()

        def broken(*args):
            print(message, file=sys.stderr)
            raise RuntimeError(message)

        with (redirect_stderr(err), redirect_stdout(out), patch.object(sys, "stdin", StringIO(message)),
              patch.object(example, "setup", return_value=(None, None)),
              patch.object(example, "predict", side_effect=broken), self.assertRaises(SystemExit)):
            example.main([])
        self.assertNotIn(message, err.getvalue() + out.getvalue())

    def test_one_request_one_prediction(self):
        message = "La carta del castello"
        out = StringIO()
        with (redirect_stderr(StringIO()), redirect_stdout(out),
              patch.object(sys, "stdin", StringIO(message)),
              patch.object(example, "setup", return_value=("study", "machine")),
              patch.object(example, "predict", return_value={"base": "FREEZE"}) as predict):
            example.main(["--locale", "it-IT"])
        predict.assert_called_once_with("study", "machine", message, "it-IT")
        self.assertEqual(json.loads(out.getvalue()), {"base": "FREEZE"})


@unittest.skipUnless(find_spec("numpy") and find_spec("scipy"), "Requires the study environment")
class ModelTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from scope.edits import Head

        bank = np.zeros((14, 1, 3))
        bank[0, 0, 1], bank[4, 0, 1], bank[7, 0, 2] = 2, 4, 3
        route = np.zeros(14, dtype=int)
        route[0], route[7] = 1, 2
        state = dict(
            bias=np.zeros(3),
            wide_all=np.array([[0, 0, 3], [0, 0, 0]]),
            wide_late=np.array([[0, 2, 0], [0, 0, 0]]),
            pool_z=np.array([[0, 1, 0], [0, 0, 0]]),
            pool_xz=np.eye(3),
        )
        self.study = example.Study(["paper", "coin", "key"], (), Head(np.zeros((1, 3)),
                                     np.array([1, 0, 0])), bank, route, state, True)
        self.vectors = np.array([[5.0]]), np.ones((1, 1)), np.ones((1, 2))

    def test_locale_only_affects_the_two_routed_controls(self):
        a = example.classify(self.study, self.vectors, "en-US")
        b = example.classify(self.study, self.vectors, "it-IT")
        self.assertEqual(a["adjusted_placement"], dict(label="coin", local_matrix_used=False))
        self.assertEqual(b["adjusted_placement"], dict(label="key", local_matrix_used=True))
        self.assertEqual((a["narrow_locale_only"], b["narrow_locale_only"]), ("coin", "key"))
        for r in (a, b):
            self.assertEqual((r["base"], r["narrow_all_write"]), ("paper", "coin"))
            self.assertEqual((r["wide_all"], r["wide_late"]), ("key", "coin"))
            self.assertEqual((r["pool_z"], r["pool_xz"]), ("coin", "paper"))

    def test_single_neutral_encode_has_no_locale_or_labels(self):
        machine = Mock()
        machine.torch.inference_mode.return_value = nullcontext()
        with (patch("scope.capture.encode", return_value="raw") as encode,
              patch("forwarding.refinement.encode", return_value=self.vectors)):
            example.predict(self.study, machine, "A fictional castle", "it-IT")
        encode.assert_called_once_with(machine, ["A fictional castle"])

    def test_changed_state_hash_fails_before_data_loading(self):
        args = Mock(selection=None)
        with (patch("forwarding.refinement.basis", return_value={"state": "changed"}),
              patch("forwarding.refinement.prepare") as prepare,
              self.assertRaisesRegex(ValueError, "provenance")):
            example.load_study(args)
        prepare.assert_not_called()


if __name__ == "__main__":
    unittest.main()
