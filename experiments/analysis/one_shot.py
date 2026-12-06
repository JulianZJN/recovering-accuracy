#!/usr/bin/env python3
"""One-shot pruning gains for each return rule, including calibrated Brier.

Rebuilds the one-shot pruning table from the exported vision state table
(14,400 checkpoints, 30 panels). For each panel and each one-shot setting (prune at
epoch t, keep k candidates by raw log-loss), the gain of a return rule is the test
error of its pick among the survivors' final checkpoints minus that among every
epoch the candidates reached. Tie rules follow the round-04 recompute script.

Before writing, the script checks that the four rules already in data/one_shot_reference.csv
are reproduced exactly; the calibrated Brier column is new.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

SCORE = dict(raw_nll="raw_nll", brier="raw_brier", ts_nll="ts_nll_oof",
             ts_brier="ts_brier_oof_same_beta", error_latest="val_err_pp")
SETTINGS = [(2, 8), (5, 8), (8, 1), (12, 2)]


def win(states, rule):
    def criterion(key):
        score = states[key][SCORE[rule]]
        return (score, -key[1], key[0]) if rule == "error_latest" else (score, *key)
    return min(states, key=criterion)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    panels = defaultdict(dict)
    with gzip.open(args.states, "rt", newline="") as fh:
        for row in csv.DictReader(fh):
            rec = {k: float(row[v]) for k, v in SCORE.items()}
            rec = {v: rec[k] for k, v in SCORE.items()}
            rec["test"] = float(row["test_err_pp"])
            panels[(row["task"], int(row["seed"]))][(row["state_id"], int(row["epoch"]))] = rec
    assert len(panels) == 30 and sum(len(p) for p in panels.values()) == 14400

    out = {}
    for t, k in SETTINGS:
        per_task = defaultdict(lambda: defaultdict(list))
        for (task, seed), s in panels.items():
            traj = sorted({c for c, _ in s})
            kept = sorted(traj, key=lambda c: (s[c, t]["raw_nll"], c))[:k]
            surv = {(c, 20): s[c, 20] for c in kept}
            reach = {(c, e): s[c, e] for c in traj for e in range(1, t + 1)}
            reach.update({(c, e): s[c, e] for c in kept for e in range(t + 1, 21)})
            for rule in SCORE:
                gain = surv[win(surv, rule)]["test"] - reach[win(reach, rule)]["test"]
                per_task[rule][task].append(gain)
            avail = min(r["test"] for r in surv.values()) - min(r["test"] for r in reach.values())
            per_task["avail"][task].append(avail)
        out[f"{t}_{k}"] = {rule: fmean(fmean(v) for v in tasks.values()) for rule, tasks in per_task.items()}

    # exact reproduction of the archived cells
    ref = {}
    for r in csv.DictReader(open(args.reference)):
        if r["monitor"] == "raw_nll" and r["scope"] == "S_reach":
            ref[(int(r["t"]), int(r["k"]), r["rule"])] = (float(r["gain"]), float(r["avail"]))
    for (t, k, rule), (gain, avail) in ref.items():
        assert abs(out[f"{t}_{k}"][rule] - gain) < 1e-9, (t, k, rule, out[f"{t}_{k}"][rule], gain)
        assert abs(out[f"{t}_{k}"]["avail"] - avail) < 1e-9, (t, k, "avail")
    print(f"reproduced {len(ref)} archived cells exactly")
    args.output.write_text(json.dumps(
        {"source": str(args.states), "monitor": "raw_nll", "scope": "S_reach",
         "unit": "test error removed, pp, mean over tasks of seed means", "cells": out}, indent=1))
    for key, d in out.items():
        print(key, {r: round(v, 3) for r, v in d.items()})


if __name__ == "__main__":
    main()
