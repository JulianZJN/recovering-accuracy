"""Run a small CPU successive-halving search and re-select its return."""

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split

from recovering_accuracy import Checkpoint, select
from recovering_accuracy.selection import RULES, SCOPES, choose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    x, y = load_digits(return_X_y=True)
    x = x / 16.0
    x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2, stratify=y, random_state=7)
    models = {
        i: SGDClassifier(loss="log_loss", learning_rate="constant", eta0=lr, alpha=wd, random_state=7)
        for i, (lr, wd) in enumerate(product((0.01, 0.04, 0.16, 0.64), (0.0001, 0.01)))
    }
    survivors, checkpoints = list(models), []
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
        if budget < 9:
            ranking = select(rung, rule="raw_nll").rows
            survivors = [row.checkpoint.config_id for row in
                         sorted(ranking, key=lambda row: (row.scores.raw_nll, row.checkpoint.config_id))[:len(rung)//2]]
        previous = budget
    manifest = [dict(asdict(cp), predictions=cp.predictions.name) for cp in checkpoints]
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    result = select(checkpoints, rule="raw_nll", scope="final_rung")
    scores = {row.checkpoint: row.scores for row in result.rows}
    native = result.winner
    print(f"Native return (raw_nll, final_rung): config {native.config_id}, epoch {native.budget}, "
          f"validation score {scores[native].raw_nll:.6f}")
    print()
    print(f"{'Rule':<11} {'Scope':<14} {'Config':>6} {'Epoch':>5} {'Validation score':>16}")
    for rule in RULES:
        for scope in SCOPES:
            cp = choose(result.rows, rule=rule, scope=scope)
            print(f"{rule:<11} {scope:<14} {cp.config_id:>6} {cp.budget:>5} {getattr(scores[cp], rule):>16.6f}")


if __name__ == "__main__":
    main()
