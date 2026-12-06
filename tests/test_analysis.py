import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np


class PoolAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[1] / "experiments" / "analysis"
        with patch.object(sys, "path", [str(source), *sys.path]):
            cls.inputs = importlib.import_module("pool_inputs")
            cls.analysis = importlib.import_module("validation_size")

    def test_language_logits_restore_split_order_and_mask(self):
        labels = {"val": np.array([0, 2]), "test": np.array([1])}
        support = {"val": {"a": (0, 2), "b": (1, 3)}, "test": {"c": (0, 3)}}
        rows = [
            dict(step=32, split="val", id="b", gold=2, option_logprobs=[1, 2, 3]),
            dict(step=32, split="test", id="c", gold=1, option_logprobs=[4, 5, 6]),
            dict(step=32, split="val", id="a", gold=0, option_logprobs=[7, 8]),
        ]
        with TemporaryDirectory() as d:
            path = Path(d)/"predictions.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            panel = self.inputs.Panel("language", "example", 0, [path], (32,), 3, labels, support)
            pack = self.inputs.load_candidate(panel, path)
            np.testing.assert_array_equal(pack["val"], [[[7, 8, -np.inf], [1, 2, 3]]])
            np.testing.assert_array_equal(pack["test"], [[[4, 5, 6]]])
            path.write_text("\n".join(map(json.dumps, rows[:-1])))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                self.inputs.load_candidate(panel, path)

    def test_swapped_halves_share_no_labels_between_roles(self):
        labels = {"val": np.arange(400) % 3, "test": np.arange(801) % 3}
        panel = self.inputs.Panel("language", "example", 0, [], (32,), 3, labels, {})
        cohorts = self.analysis.make_cohorts(panel)
        self.assertEqual(len(cohorts), 43)
        last_a, last_b = cohorts[-2:]
        np.testing.assert_array_equal(last_a.fit_test, last_b.eval_test)
        np.testing.assert_array_equal(last_b.fit_test, last_a.eval_test)
        self.assertEqual(np.intersect1d(last_a.fit_test, last_a.eval_test).size, 0)

    def test_selected_state_is_scored_and_identified_in_both_domains(self):
        labels = {r: np.array([0, 1, 0, 1]) for r in ("val", "test")}
        cohort = self.analysis.Cohort("full_val", (0,), np.arange(4), np.array([], dtype=int),
                                      np.arange(4), labels["val"], np.array([0, 0, 1, 1]))
        logits = {r: np.array([[[1., 0.], [0., 2.], [.5, 0.], [0., .3]]]) for r in labels}
        scores = (0.2, 0.2, 0.1, 0.1, 0)
        winners = [[((0,), 0, 0, scores)] * len(self.analysis.RULES)]
        for domain, name, expected in (("vision", "model.logits.npz", "model"),
                                       ("language", "model/predictions.jsonl", "model")):
            with self.subTest(domain=domain), patch.object(self.analysis, "load_candidate", return_value=logits):
                panel = self.inputs.Panel(domain, "example", 0, [Path(name)], (1,), 2, labels, {})
                selected, = self.analysis.evaluate_panel((panel, [cohort], winners, [(0, 1, 1, 1)]))
                outcome = selected["returned"]["cal_Brier"]
                self.assertEqual(outcome["candidate"], expected)
                self.assertEqual(outcome["test_error_count"], 0)
                self.assertGreater(outcome["test_cal_nll_mnats"], 0)

    def test_validation_size_cli_writes_both_artifacts(self):
        result = {"summary": {"by_modality_design": []}, "cohorts": []}
        with TemporaryDirectory() as directory, patch.object(self.analysis, "run", return_value=result):
            with patch.object(sys, "argv", ["validation_size", "vision", "language", "splits", directory,
                                             "--workers", "1"]):
                self.analysis.main()
            self.assertEqual(json.loads((Path(directory)/"validation_size.json").read_text()), result)
            self.assertIn("Whole-pool validation-size", (Path(directory)/"validation_size.md").read_text())

    def test_vision_archive_rejects_ambiguous_candidate_paths(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            candidates = []
            for subdir in ("part-a", "part-b"):
                path = root/subdir/"example__recipe__s0.done.json"
                path.parent.mkdir()
                path.touch()
                candidates.append(path)
            self.assertEqual(self.inputs.vision_artifacts(root/"part-a", "example", 0), candidates[:1])
            with self.assertRaisesRegex(ValueError, "Duplicate candidate artifacts"):
                self.inputs.vision_artifacts(root, "example", 0)
