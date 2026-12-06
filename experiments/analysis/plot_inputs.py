"""Build the example trajectory and proposal series used in the paper plots."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def proposals(root):
    groups = defaultdict(lambda: defaultdict(list))
    for cell in sorted(root.glob("cell_*")):
        meta = json.loads((cell / "summary.json").read_text())["cell"]
        new = []
        with (cell / "runs.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["status"] == "ok" and int(float(row["previous_epoch"])) == 0:
                    new.append((int(row["native_trial"]), float(json.loads(row["config"])["lr"])))
        group = groups[meta["proposer"], meta["monitor"]]
        for i, (_, rate) in enumerate(sorted(new, key=lambda pair: pair[0])):
            group[i].append(rate)
    if len(groups) != 9:
        raise ValueError("Expected nine proposer/monitor groups")
    result = {}
    for (proposer, monitor), by_index in sorted(groups.items()):
        count = len(by_index[0])
        minimum = max(3, count // 2)
        stop = max(by_index) + 1
        steps, rates = [], []
        for i in range(stop):
            if len(by_index[i]) < minimum:
                break
            window = [rate for m in range(max(0, i-3), min(stop, i+4))
                      if len(by_index[m]) >= minimum for rate in by_index[m]]
            steps.append(i+1)
            rates.append(float(np.median(window)))
        result[f"{proposer}__{monitor}"] = dict(proposal_idx=steps, rolling7_median_lr=rates)
    return result


def dtd_rows(states, reference):
    with gzip.open(reference, "rt") as stream:
        panel, = [p for p in json.load(stream)["panels"] if p["task"] == "dtd" and p["seed"] == 0]
    saved = {(candidate, int(epoch)): row["raw_NLL"] for candidate, curve in panel["states"].items()
             for epoch, row in curve.items()}
    with gzip.open(states, "rt", newline="") as stream:
        rows = [dict(candidate=row["state_id"], epoch=int(row["epoch"]),
                     raw_NLL=saved[row["state_id"], int(row["epoch"])],
                     test_error_pp=float(row["test_err_pp"])) for row in csv.DictReader(stream)
                if row["task"] == "dtd" and int(row["seed"]) == 0]
    if len(rows) != 480 or len({(row["candidate"], row["epoch"]) for row in rows}) != 480:
        raise ValueError("Expected all 24 candidates and 20 epochs in the DTD example")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("vision_states", type=Path)
    p.add_argument("vision_reference", type=Path)
    p.add_argument("vision_searches", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "example_trajectory.json").write_text(
        json.dumps(dict(dtd_all_states=dtd_rows(args.vision_states, args.vision_reference))))
    (args.output / "proposal_series.json").write_text(json.dumps(
        dict(vision_proposal_series=dict(lr_proposal_series=proposals(args.vision_searches)))))


if __name__ == "__main__":
    main()
