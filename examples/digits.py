"""Run a small CPU successive-halving search and re-select its return."""

import argparse
from copy import deepcopy
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split

from recovering_accuracy import Checkpoint, select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    x, y = load_digits(return_X_y=True)
    x = x / 16.0
    x_train, x_rest, y_train, y_rest = train_test_split(x, y, test_size=0.4, stratify=y, random_state=7)
    x_val, x_test, y_val, y_test = train_test_split(x_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=7)
    models = {
        i: SGDClassifier(loss="log_loss", learning_rate="constant", eta0=lr, alpha=wd, random_state=7)
        for i, (lr, wd) in enumerate(product((0.01, 0.04, 0.16, 0.64), (0.0001, 0.01)))
    }
    survivors, checkpoints, snapshots = list(models), [], {}
    previous = 0
    for budget in (1, 3, 9):
        rung = []
        for config in survivors:
            model = models[config]
            for _ in range(previous, budget):
                model.partial_fit(x_train, y_train, classes=np.arange(10))
            path = args.output / f"{config}-{budget}.npz"
            np.savez_compressed(path, logits=model.decision_function(x_val), labels=y_val)
            cp = Checkpoint(config, budget, budget == 9, path)
            checkpoints.append(cp)
            rung.append(cp)
            snapshots[config, budget] = deepcopy(model)
        if budget < 9:
            ranking = select(rung, rule="raw_nll").rows
            survivors = [row.checkpoint.config_id for row in
                         sorted(ranking, key=lambda row: (row.scores.raw_nll, row.checkpoint.config_id))[:len(rung)//2]]
        previous = budget
    manifest = [dict(asdict(cp), predictions=cp.predictions.name) for cp in checkpoints]
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for name, rule, scope in (("Native example return", "raw_nll", "final_rung"),
                              ("Re-selection", "cal_brier", "all_evaluated")):
        cp = select(checkpoints, rule=rule, scope=scope).winner
        model = snapshots[cp.config_id, cp.budget]
        error = 100 * np.mean(model.decision_function(x_test).argmax(axis=1) != y_test)
        print(f"{name}: config {cp.config_id}, epoch {cp.budget}, test error {error:.2f}%")


if __name__ == "__main__":
    main()
