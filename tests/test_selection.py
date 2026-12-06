from contextlib import redirect_stdout
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from recovering_accuracy import Checkpoint, Scores, fit_inverse_temperature, score_predictions, select
from recovering_accuracy.adapters import from_hf_trainer, from_optuna, from_smac
from recovering_accuracy.cli import main
from recovering_accuracy.scores import stratified_halves
from recovering_accuracy.selection import ScoredCheckpoint, choose


class ScoringTests(unittest.TestCase):
    def test_scores_on_uniform_valid_options(self):
        z = np.array([[0, 0, -np.inf], [0, 0, -np.inf], [0, 0, 0], [0, 0, 0]])
        y = [0, 1, 0, 2]
        scores = score_predictions(z, y)
        self.assertAlmostEqual(scores.raw_nll, (math.log(2) + math.log(3)) / 2)
        self.assertAlmostEqual(scores.raw_brier, (0.5 + 2/3) / 2)
        self.assertEqual(scores.val_error, 0.5)
        self.assertAlmostEqual(scores.cal_nll, scores.raw_nll)
        self.assertAlmostEqual(scores.cal_brier, scores.raw_brier)

    def test_inverse_temperature_and_endpoints(self):
        self.assertAlmostEqual(fit_inverse_temperature([[1, 0]] * 4, [0, 0, 0, 1]), math.log(3))
        self.assertEqual(fit_inverse_temperature([[1, 0]] * 2, [0, 0]), 20)
        self.assertEqual(fit_inverse_temperature([[1, 0]] * 2, [1, 1]), 0.05)

    def test_fold_stratification_keeps_singletons_and_odd_counts(self):
        labels = np.array([0, 0, 0, 1, 2, 2, 2])
        folds = stratified_halves(labels, seed=17)
        self.assertEqual(sorted(np.bincount(folds)), [3, 4])
        for k in np.unique(labels):
            a, b = np.bincount(folds[labels == k], minlength=2)
            self.assertLessEqual(abs(a-b), 1)
        np.testing.assert_array_equal(folds, stratified_halves(labels, seed=17))

    def test_bad_mask_and_label(self):
        with self.assertRaisesRegex(ValueError, "valid options"):
            score_predictions([[0, -np.inf], [0, -np.inf]], [1, 1])
        with self.assertRaisesRegex(ValueError, "integer"):
            score_predictions([[0, 1], [0, 1]], [0.0, 1.0])


class SelectionTests(unittest.TestCase):
    def test_ties_and_final_scope(self):
        early = Checkpoint(4, 1, False, Path("early"))
        late = Checkpoint(2, 3, True, Path("late"))
        late_large_id = Checkpoint(9, 3, True, Path("later-large-id"))
        score = Scores(.1, .2, .3, .4, .5)
        rows = [ScoredCheckpoint(cp, score) for cp in (late_large_id, late, early)]
        self.assertEqual(choose(rows), early)
        self.assertEqual(choose(rows, rule="val_error"), late)
        self.assertEqual(choose(rows, scope="final_rung"), late)
        with self.assertRaisesRegex(ValueError, "No eligible"):
            choose(rows[-1:], scope="final_rung")

    def test_npz_manifest_and_cli(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root/"0.npz", logits=[[0, 1], [1, 0]], labels=[1, 0])
            np.savez(root/"1.npz", logits=[[0, 0], [0, 0]], labels=[1, 0])
            records = [
                dict(config_id=0, budget=1, is_final=False, predictions="0.npz"),
                dict(config_id=1, budget=2, is_final=True, predictions="1.npz"),
            ]
            manifest = root/"manifest.json"
            manifest.write_text(json.dumps(records))
            stream = StringIO()
            with redirect_stdout(stream):
                main(["select", str(manifest), "--scope", "final_rung"])
            result = json.loads(stream.getvalue())
            self.assertEqual(result["winner"]["config_id"], 1)
            self.assertEqual(len(result["rows"]), 2)
            np.savez(root/"1.npz", logits=[[0, 0], [0, 0]], labels=[0, 1])
            with self.assertRaisesRegex(ValueError, "ordering"):
                select([Checkpoint(i, i+1, bool(i), root/f"{i}.npz") for i in range(2)])


class AdapterTests(unittest.TestCase):
    def test_smac_and_optuna_archives(self):
        with TemporaryDirectory() as tmp:
            history = Path(tmp)/"runhistory.json"
            code = dict(status=1, config_id=3, instance=None, seed=4)
            history.write_text(json.dumps(dict(data=[dict(code, budget=2), dict(code, budget=4),
                                                     dict(code, budget=8, status=2)])))
            cp = from_smac(history, {(3, 4): "four.npz"}, max_budget=4)
            self.assertEqual(cp, (Checkpoint(3, 4, True, Path("four.npz")),))
            with self.assertRaisesRegex(ValueError, "without evaluated"):
                from_smac(history, {(3, 8): "eight.npz"}, max_budget=8)
        trials = [SimpleNamespace(number=i, state=SimpleNamespace(name=state),
                                  intermediate_values={2: 0.4, 4: 0.3})
                  for i, state in enumerate(("PRUNED", "COMPLETE", "FAIL"))]
        study = SimpleNamespace(get_trials=lambda **kwargs: trials)
        self.assertEqual(from_optuna(study, {(0, 2): "pruned.npz"}, max_budget=4),
                         (Checkpoint(0, 2, False, Path("pruned.npz")),))
        with self.assertRaisesRegex(ValueError, "without evaluated"):
            from_optuna(study, {(2, 4): "failed.npz"}, max_budget=4)

    def test_hf_export_without_a_model_download(self):
        from contextlib import nullcontext

        class Tensor:
            def __init__(self, value):
                self.value = np.asarray(value)

            def to(self, device):
                return self

            def numpy(self):
                return self.value

            cpu = detach = float = lambda self: self

        class Classifier:
            def to(self, device):
                return self

            def eval(self):
                return self

            def __call__(self, inputs):
                return SimpleNamespace(logits=inputs)

        torch = SimpleNamespace(inference_mode=nullcontext, Tensor=Tensor)
        with TemporaryDirectory() as tmp, patch.dict("sys.modules", {"torch": torch}):
            root = Path(tmp)
            (root/"checkpoint-2").mkdir()
            (root/"checkpoint-10").mkdir()
            batches = [{"inputs": Tensor([[0.1, 0.9], [0.7, 0.3]]), "labels": Tensor([1, 0])}]
            archive = tuple(from_hf_trainer(root, batches, root/"preds", final_step=10,
                                            model_loader=lambda path: Classifier()))
            self.assertEqual([cp.budget for cp in archive], [2, 10])
            self.assertEqual(select(archive, scope="final_rung").winner.budget, 10)


if __name__ == "__main__":
    unittest.main()
