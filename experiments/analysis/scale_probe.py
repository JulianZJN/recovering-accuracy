"""Rebuild the norm and direction probes for the three vision seeds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest, t

from pool_inputs import V_TASKS, vision_panels

MONITORS = ("nll", "scale_frozen_ep1", "dir_frozen_ep1", "median_ce", "ls_eval_01", "train_loss")
BOOTSTRAP_SEED = 202611301030
BOOTSTRAP_DRAWS = 20000


def task_draws(n):
    return np.random.default_rng(BOOTSTRAP_SEED).integers(n, size=(BOOTSTRAP_DRAWS, n))


def percentile_ci(values, draws):
    return tuple(float(q) for q in np.quantile(np.asarray(values)[draws].mean(axis=1), (.025, .975)))


def inference(values):
    values = tuple(values)
    n = len(values)
    if n < 2 or not all(math.isfinite(x) for x in values):
        raise ValueError("Expected finite paired task effects")
    center = mean(values)
    half = float(t.ppf(.975, df=n-1) * stdev(values) / n**.5)
    lo, hi = percentile_ci(values, task_draws(n))
    positive = sum(x > 0 for x in values)
    negative = sum(x < 0 for x in values)
    return dict(tasks=n, mean=center, lo95=lo, hi95=hi, t_lo95=center-half, t_hi95=center+half,
                positive_tasks=positive, negative_tasks=negative, zero_tasks=n-positive-negative,
                exact_two_sided_sign_p=(float(binomtest(positive, positive+negative, .5).pvalue)
                                        if positive+negative else 1.))


def write_csv(path, data):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def curves(logits, labels):
    z = logits.astype(np.float64)
    z -= z.mean(axis=-1, keepdims=True)
    y = z[:, np.arange(len(labels)), labels]
    norms = np.linalg.norm(z, axis=-1).mean(axis=-1)
    base = norms[0]
    scale_ratio = np.divide(base, norms, out=np.zeros_like(norms), where=norms > 0)
    direction_ratio = norms / base if base > 0 else np.zeros_like(norms)
    raw = logsumexp(z, axis=-1) - y
    scaled = logsumexp(z * scale_ratio[:, None, None], axis=-1) - y * scale_ratio[:, None]
    direction = logsumexp(z[:1] * direction_ratio[:, None, None], axis=-1) - y[:1] * direction_ratio[:, None]
    return dict(nll=raw.mean(axis=-1), scale_frozen_ep1=scaled.mean(axis=-1),
                dir_frozen_ep1=direction.mean(axis=-1), median_ce=np.median(raw, axis=-1),
                ls_eval_01=(raw + .1*y).mean(axis=-1)), norms


def solve(score, test):
    selected = np.argmin(score, axis=1)
    global_candidate, global_epoch = np.unravel_index(score.argmin(), score.shape)
    own_penalty = test[np.arange(len(selected)), selected] - test[:, -1]
    return selected, own_penalty, int(global_candidate), int(global_epoch)


def panel(task, seed, inputs):
    paths = [p.with_name(p.name.replace(".logits.npz", ".done.json")) for p in inputs]
    codes = [p.name.removesuffix(".done.json") for p in paths]
    all_scores, all_norms, terminal = [], [], []
    expected_labels = None
    for path in paths:
        with np.load(path.with_name(path.name.replace(".done.json", ".logits.npz")), allow_pickle=False) as z:
            labels = z["val_labels"]
            if expected_labels is None:
                expected_labels = labels
            elif not np.array_equal(expected_labels, labels):
                raise ValueError("Mechanism validation row order changed")
            score, norm = curves(z["val_logits"], labels)
        meta = json.loads(path.read_text())["curves"]
        if [r["epoch"] for r in meta] != list(range(1,21)):
            raise ValueError("Wrong archived epochs")
        score["nll"] = np.array([r["val_loss"] for r in meta])  # Original reported monitor.
        score["train_loss"] = np.array([r["train_loss"] for r in meta])
        all_scores.append(score)
        all_norms.append(norm)
        terminal.append(meta)
    test = np.array([[c["test_err"] for c in meta] for meta in terminal])
    scores, cases, summary = [], [], []
    ctx = dict(task=task, seed=seed)
    for monitor in MONITORS:
        matrix = np.stack([score[monitor] for score in all_scores])
        if not np.isfinite(matrix).all():
            raise ValueError(f"Invalid mechanism scores for {monitor}")
        selected, penalty, i, e = solve(matrix, test)
        summary.append(dict(ctx, monitor=monitor, within_candidate_penalty_pp=float(penalty.mean()),
                            final_candidate=codes[i], final_epoch=e+1, final_error_pp=float(test[i,e])))
        for j, code in enumerate(codes):
            t = int(selected[j])
            cases.append(dict(ctx, monitor=monitor, candidate=code, selected_epoch=t+1,
                              selected_error_pp=float(test[j,t]), cap_error_pp=float(test[j,-1]),
                              within_candidate_penalty_pp=float(penalty[j]), globally_selected=int(j==i)))
            scores.extend(dict(ctx, monitor=monitor, candidate=code, epoch=k+1, score=float(v),
                               centered_mean_l2=float(all_norms[j][k]),
                               zero_scale=int(all_norms[j][k]==0))
                          for k,v in enumerate(matrix[j]))
    return scores, cases, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("vision_root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    panes = vision_panels(a.vision_root)
    per_task = []
    with ThreadPoolExecutor(a.workers) as pool:
        jobs = [pool.submit(panel, p.task, p.seed, p.candidates) for p in panes]
        for job in jobs:
            per_task.extend(job.result()[2])
    by_key = {(r["task"],r["seed"],r["monitor"]):r for r in per_task}
    effects, intervals = [], []
    for m in MONITORS:
        for metric in ("within_candidate_penalty_pp","final_error_pp"):
            by_task = []
            for t in sorted(V_TASKS):
                base = mean(by_key[t,s,"nll"][metric] for s in range(3))
                selected = mean(by_key[t,s,m][metric] for s in range(3))
                by_task.append(selected-base)
                effects.append(dict(monitor=m,metric=metric,task=t,mean_value=selected,
                                    raw_nll_value=base,delta_vs_nll=selected-base))
            intervals.append(dict(monitor=m,metric=metric,contrast="monitor_minus_raw_nll",
                                  **inference(by_task)))

    a.output.mkdir(parents=True, exist_ok=True)
    write_csv(a.output/"mechanism_task_effects.csv", effects)
    write_csv(a.output/"mechanism_monitor_intervals_three_seed.csv", intervals)


if __name__ == "__main__":
    main()
