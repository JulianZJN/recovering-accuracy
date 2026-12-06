"""Replay proper scores on fixed multiple-choice candidate pools."""
import argparse
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from statistics import fmean

import numpy as np
from archive_scores import split_folds
from score_inputs import heldout_for_actions, split_ids
from vision_pool_design import fit_beta_brier, per_example_losses, task_bootstrap_ci


STEPS = tuple(range(32, 513, 32))
MON = ("raw_NLL", "brier", "xfit_TS_NLL", "TS_Brier_NLLfit", "TS_Brier_Brierfit")


def score(arg):
    cid, record, ids, directory = arg
    old = record["scores"]
    by_step = defaultdict(dict)
    with (directory / "validation.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r["step"] not in STEPS:
                continue
            rows = by_step[r["step"]]
            assert r["split"] == "val" and r["id"] not in rows
            rows[r["id"]] = (r["option_logprobs"], r["gold"])
    vals = {}
    for t in STEPS:
        rows = by_step[t]
        assert set(rows) == set(ids)
        xs, ys = zip(*(rows[i] for i in ids))
        y = np.asarray(ys)
        x = np.full((len(y), max(map(len, xs))), -np.inf)
        for i, row in enumerate(xs):
            x[i, :len(row)] = row
        x -= x.max(axis=1, keepdims=True)
        folds = split_folds(y)
        oof = np.empty((3, len(y)))
        betas = old["beta_curve"][str(t)]["held_fold_betas"]
        for fold, beta in enumerate(betas):
            hold = folds == fold
            oof[0, hold], oof[1, hold], _ = per_example_losses(x[hold], y[hold], beta)
            b = fit_beta_brier(x[~hold], y[~hold])
            _, oof[2, hold], _ = per_example_losses(x[hold], y[hold], b)
        canonical = [old["curves"][m][str(t)] for m in MON[:3]]
        # The archived NLL uses float32 OOF values; this also checks the fold-to-beta mapping.
        np.testing.assert_allclose(oof[0].mean(), canonical[2], rtol=2e-6, atol=2e-7)
        vals[t] = dict(zip(MON, [*canonical, oof[1].mean(), oof[2].mean()]))
    return cid, vals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("splits", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=6)
    options = p.parse_args()
    valid = json.loads((options.archive / "candidate_score_archive.json").read_text())["mc"]["validation"]
    ids = split_ids(options.splits)
    directories = {}
    for path in (options.archive / "candidates").iterdir():
        cid = path.name.rsplit("__attempt", 1)[0]
        assert cid not in directories
        directories[cid] = path
    assert set(valid) == set(directories) and len(valid) == 288
    args = [(c, v, ids[v["identity"]["task"]]["val"], directories[c]) for c, v in sorted(valid.items())]
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        curves = {}
        for i, (cid, vals) in enumerate(pool.map(score, args), 1):
            curves[cid] = vals
            if i % 24 == 0:
                print(f"Validation {i}/288", flush=True)
    panels = defaultdict(list)
    for cid, v in valid.items():
        p = v["identity"]
        panels[p["task"], p["seed"]].append(cid)
    assert len(panels) == 18 and all(len(cs) == 16 for cs in panels.values())
    choices = []
    for (task, seed), cs in sorted(panels.items()):
        backbones, recipes = defaultdict(list), defaultdict(list)
        for c in cs:
            p = valid[c]["identity"]
            backbones[p["model"]].append(c)
            recipes[p["lr"], p["rank"]].append(c)
        assert len(backbones) == len(recipes) == 4 and all(len(g) == 4 for g in [*backbones.values(), *recipes.values()])
        for scope, groups in (("within_trajectory", [[c] for c in cs]), ("within_backbone_4", backbones.values()),
                              ("cross_16", [cs]), ("heterogeneous_4_same_recipe", recipes.values())):
            for group in groups:
                for m in MON:
                    _, c, t = min((curves[c][t][m], c, t) for c in group for t in STEPS)
                    choices.append((scope, task, seed, m, c, t))

    # All actions are fixed on validation before reading any held-out rows.
    needed = defaultdict(set)
    for _, _, _, _, c, t in choices:
        needed[c].add(t)
    outcomes = {}
    for c, steps in needed.items():
        v = valid[c]
        beta = {t: v["scores"]["beta_curve"][str(t)]["beta_star"] for t in steps}
        _, outcomes[c] = heldout_for_actions(directories[c] / "heldout.opaque.jsonl", steps,
                                             ids[v["identity"]["task"]]["test"], beta)
    groups = defaultdict(list)
    for scope, task, seed, m, c, t in choices:
        groups[scope, task, m].append(outcomes[c][t])
    tasks = sorted({t for _, t, _ in groups})
    summary = {}
    for scope in sorted({s for s, _, _ in groups}):
        summary[scope] = {}
        for metric in ("test_error_pp", "cal_NLL", "cal_Brier"):
            means = {m: [fmean(r[metric] for r in groups[scope, task, m]) for task in tasks] for m in MON}
            summary[scope][metric] = dict(means={m: fmean(vals) for m, vals in means.items()},
                                          contrasts={f"{a} minus {b}": task_bootstrap_ci(list(np.subtract(means[a], means[b])))
                                                     for a, b in combinations(MON, 2)})
    out = options.output
    tmp = out.with_suffix(".partial")
    tmp.write_text(json.dumps(dict(trajectories=len(curves), states=sum(map(len, curves.values())),
                                   panels=len(panels), tasks=tasks, decisions=len(choices), summary=summary),
                              indent=2, allow_nan=False))
    os.replace(tmp, out)
    print("Saved", out, flush=True)


if __name__ == "__main__":
    main()
