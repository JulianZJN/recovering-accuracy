"""Paired intervals used by the paper's real-search tables."""
from collections import defaultdict
import random
from statistics import mean

import numpy as np

LM_MONITORS = ("raw_nll", "cal_nll", "cal_brier", "val_error")
CELL_FIELDS = ("dataset", "backbone", "seed", "proposer", "monitor")


def identity(cell):
    return tuple(cell[k] for k in CELL_FIELDS[:-1]) + (
        "raw_Brier" if cell["monitor"] == "Brier" else cell["monitor"],
    )


def comparison(paired, left, right):
    deltas = []
    contexts = defaultdict(list)
    for key, by_monitor in sorted(paired.items()):
        av = left(by_monitor)
        bv = right(by_monitor)
        deltas.append(dict(context=key, left_pp=av, right_pp=bv, left_minus_right_pp=av-bv))
        contexts[key[:3]].append(av-bv)
    clusters = np.asarray([np.mean(v) for v in contexts.values()])
    rng = np.random.default_rng(20261204)
    boot = clusters[rng.integers(0, len(clusters), (10000, len(clusters)))].mean(1)
    return dict(n=len(deltas), mean_pp=float(clusters.mean()), bootstrap_clusters=len(clusters),
                interval_pp=np.quantile(boot, [.025, .975]).tolist(), pairs=deltas)


def lm_error(entry, rule, retained="all_evaluated"):
    if rule == "native":
        selected = entry["native"]
    else:
        archive = entry[retained]
        selected = archive["picks"][rule] if archive else None
    return selected["test_error_pp"] if selected else None


def paired_stats(blocks, value, group=lambda key: True):
    clusters = defaultdict(list)
    for key, arms in sorted(blocks.items()):
        if group(key) and set(arms) == set(LM_MONITORS):
            delta = value(arms)
            if delta is not None:
                clusters[key[1:]].append(delta)
    if not clusters:
        return dict(n=0, clusters=0, mean_pp=None, ci95_pp=None)
    data = list(clusters.values())
    flat = [v for d in data for v in d]
    ci = None
    if len(data) >= 2:
        rng = random.Random(0)
        boot = sorted(mean(v for d in rng.choices(data, k=len(data)) for v in d) for _ in range(4_000))
        ci = [boot[100], boot[3899]]
    return dict(n=len(flat), clusters=len(data), mean_pp=mean(flat), ci95_pp=ci)
