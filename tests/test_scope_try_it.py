"""Exercise the live dispatcher with tiny classifiers and a mocked local encoder."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scope import try_it
from scope.edits import Batch, Head
from scope.gate import Hybrid
from scope.reuse import Reuse, Switch


def constant(scores):
    return Head(np.zeros((2, 3)), np.array(scores, dtype=float))


class ScopeDemoTest(unittest.TestCase):
    def setUp(self):
        switch = Switch.learn([[0, 1, 2], [0, 1, 2], [1, 0, 2], [0, 1, 2]])
        shared = constant([2, 1.75, 0])
        self.local = constant([0, 3, 1])
        self.tools = tuple(Mock(w=self.local.w, side_effect=self.local) for _ in range(4))
        self.model = Hybrid(Reuse(shared, shared, switch), self.tools)
        self.vectors = np.zeros((1, 1)), np.ones((1, 1))
        self.labels = ["light", "music", "clock"]
        self.rule = dict(threshold=0.25, mix=0.5)

    def explain(self, locale, **settings):
        return try_it.explain(self.model, self.vectors, self.labels, locale,
                              {**self.rule, **settings})

    def test_call_at_threshold_only_evaluates_the_chosen_locale(self):
        result = self.explain("es-ES")
        self.assertEqual([tool.call_count for tool in self.tools], [0, 1, 0, 0])
        self.assertEqual(result["shared_top_two"], [
            dict(label="light", logit=2.0), dict(label="music", logit=1.75),
        ])
        self.assertEqual(result["score_gap"], result["call_threshold"])
        self.assertTrue(result["locale_classifier_called"])
        self.assertEqual(result["locale_weight"], 0.5)
        self.assertFalse(result["rule_table_changed_label"])
        self.assertEqual(result["final_label"], "music")

    def test_rule_table_can_change_label_without_calling_any_classifier(self):
        result = self.explain("de-DE", threshold=0.24)
        for tool in self.tools:
            tool.assert_not_called()
        self.assertFalse(result["locale_classifier_called"])
        self.assertEqual(result["locale_weight"], 0.0)
        self.assertEqual(result["label_before_rule_table"], "light")
        self.assertTrue(result["rule_table_changed_label"])
        self.assertEqual(result["final_label"], "music")

    def test_explanation_matches_locked_prediction_on_every_branch(self):
        for threshold in ("never", "always", 0.24, 0.25):
            for region, locale in enumerate(try_it.LOCALES):
                with self.subTest(locale=locale, threshold=threshold):
                    sample = Batch(*self.vectors, np.array([region]), None)
                    final, calls, lookups, _ = self.model.predict(
                        sample, dict(self.rule, threshold=threshold)
                    )
                    result = self.explain(locale, threshold=threshold)
                    self.assertEqual(result["final_label"], self.labels[final[0]])
                    self.assertIs(result["locale_classifier_called"], bool(calls[0]))
                    self.assertIs(result["rule_table_changed_label"], bool(lookups[0]))

    def test_invalid_lock_stops_before_reading_any_model(self):
        with (
            patch.object(try_it, "check_lock", side_effect=ValueError("changed")),
            patch.object(try_it, "unpack") as unpack,
        ):
            with self.assertRaisesRegex(ValueError, "changed"):
                try_it.load_native(Path("cache"), Path("lock"))
            unpack.assert_not_called()

    def test_tampered_selection_cannot_override_the_locked_grid(self):
        switch = self.model.system.switch
        selected = dict(self.rule, correct=27, calls=3)
        plan = dict(
            default=switch.default.tolist(),
            table=switch.local.tolist(),
            routing=dict(grid=[selected], selected=dict(selected, threshold="always")),
        )
        split = dict(labels=self.labels, locales=try_it.LOCALES)
        with (
            patch.object(try_it, "check_lock", return_value={"plans": {"native": plan}}),
            patch.object(Path, "read_bytes", return_value=json.dumps(split).encode()),
            patch.object(try_it, "unpack", return_value=(self.model,)),
        ):
            with self.assertRaisesRegex(ValueError, "threshold or mix"):
                try_it.load_native(Path("cache"), Path("lock"))

    def test_positional_message_is_rejected_without_echo(self):
        text = "This should never appear in output."
        err = StringIO()
        with (
            patch.object(sys, "argv", ["scope.try_it", text]),
            patch.object(try_it, "load_native") as load,
            redirect_stderr(err),
            self.assertRaises(SystemExit),
        ):
            try_it.main()
        self.assertNotIn(text, err.getvalue())
        load.assert_not_called()

    def test_stdin_is_one_bounded_nonempty_line(self):
        self.assertEqual(try_it.read_message(StringIO("  Météo demain ?\n")), "Météo demain ?")
        for text in ("", "  \n", "one\ntwo\n", "a\x00b", "x" * (try_it.LIMIT + 1)):
            with self.assertRaises(ValueError):
                try_it.read_message(StringIO(text))

    def test_cli_is_local_and_only_the_message_reaches_the_encoder(self):
        message = "In the cloud castle, what time is it?"
        options = ["scope.try_it", "--locale", "fr-FR", "--assets", "local-assets",
                   "--cache", "local-cache", "--lock", "chosen.json"]
        coords = Mock()
        coords.encode.return_value = self.vectors
        state = self.model, coords, self.labels, self.rule
        out, err = StringIO(), StringIO()
        with (
            patch.dict(os.environ),
            patch.object(sys, "argv", options),
            patch.object(sys, "stdin", StringIO(message)),
            patch.object(try_it, "load_native", return_value=state) as load,
            patch.object(try_it, "Machine") as machine,
            patch.object(try_it, "encode", return_value=self.vectors) as encoder,
            redirect_stdout(out), redirect_stderr(err),
        ):
            machine.return_value.torch.inference_mode.return_value = nullcontext()
            try_it.main()
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        load.assert_called_once_with(Path("local-cache"), Path("chosen.json"))
        self.assertEqual(machine.call_args.args[:2], (Path("local-assets"), "cpu"))
        encoder.assert_called_once_with(machine.return_value, [message])
        self.assertEqual(json.loads(out.getvalue())["locale"], "fr-FR")
        self.assertNotIn(message, out.getvalue() + err.getvalue())

    def test_encoder_errors_cannot_echo_the_request(self):
        message = "Private test string"
        out, err = StringIO(), StringIO()
        with (
            patch.dict(os.environ),
            patch.object(sys, "argv", ["scope.try_it"]),
            patch.object(sys, "stdin", StringIO(message)),
            patch.object(try_it, "load_native", return_value=(self.model, None, [], self.rule)),
            patch.object(try_it, "Machine") as machine,
            patch.object(try_it, "encode", side_effect=ValueError(message)),
            redirect_stdout(out), redirect_stderr(err),
        ):
            machine.return_value.torch.inference_mode.return_value = nullcontext()
            with self.assertRaises(SystemExit) as error:
                try_it.main()
        self.assertEqual(error.exception.code, 1)
        self.assertIn("could not classify", err.getvalue())
        self.assertNotIn(message, out.getvalue() + err.getvalue())
