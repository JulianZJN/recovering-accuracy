"""Estimate how the same scoring rules behave under matched candidate-pool designs."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations
import json
import math
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np
from archive_scores import fit_beta_nll, split_folds
from pool_inputs import V_TASKS as DOMAINS_10, V_CONFIGS as RECIPES_4
from pool_inputs import vision_artifacts

PERMS_24 = tuple(permutations(RECIPES_4))

def fit_beta_brier(shifted_x: np.ndarray, labels: np.ndarray) -> float:
    x64 = shifted_x.astype(np.float64, copy=False)
    rows = np.arange(len(labels))

    def obj(beta: float) -> float:
        s = x64 * beta
        s -= s.max(axis=1, keepdims=True)
        e = np.exp(s)
        p = e / e.sum(axis=1, keepdims=True)
        return float(np.mean(1.0 + (p * p).sum(axis=1) - 2.0 * p[rows, labels]))

    grid = np.geomspace(0.05, 20.0, 41)
    vals = [obj(float(b)) for b in grid]
    best_i = int(np.argmin(vals))
    a = float(grid[max(0, best_i - 1)])
    b = float(grid[min(len(grid) - 1, best_i + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = obj(c), obj(d)
    for _ in range(28):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = obj(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = obj(d)
    cand = 0.5 * (a + b)
    return float(min((0.05, float(grid[best_i]), cand, 20.0), key=obj))


def per_example_losses(logits: np.ndarray, labels: np.ndarray, beta: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = logits.astype(np.float64) * float(beta)
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    denom = e.sum(axis=1)
    log_p = z - np.log(denom)[:, None]
    p = e / denom[:, None]
    rows = np.arange(len(labels))
    nll = -log_p[rows, labels]
    brier = 1.0 + (p * p).sum(axis=1) - 2.0 * p[rows, labels]
    err = (z.argmax(axis=1) != labels).astype(np.float64)
    return nll, brier, err


def process_one_panel(args_tuple: tuple[str, str, int]) -> dict:
    runs_dir_s, task, seed = args_tuple
    runs_dir = Path(runs_dir_s)
    done_paths = vision_artifacts(runs_dir, task, seed)
    assert len(done_paths) == 24, f"Expected 24 runs for {task} s{seed}, found {len(done_paths)}"
    assert len({p.name for p in done_paths}) == 24

    panel_states = {}

    val_labels_ref, test_labels_ref, folds = None, None, None
    split_meta = {}

    for dp in done_paths:
        j = json.loads(dp.read_text())
        rid = j["run_id"]
        _, backbone, recipe, _ = rid.split("__")
        npz_path = dp.with_name(f"{rid}.logits.npz")
        with np.load(npz_path, allow_pickle=False) as z:
            vl, vy = z["val_logits"], z["val_labels"]
            tl, ty = z["test_logits"], z["test_labels"]

        if val_labels_ref is None:
            val_labels_ref, test_labels_ref = vy, ty
            folds = split_folds(vy)
            split_meta = {
                "n_train": j.get("n_train"),
                "n_val": int(len(vy)),
                "n_test": int(len(ty)),
                "n_classes": int(vl.shape[2]),
            }
        else:
            assert np.array_equal(vy, val_labels_ref) and np.array_equal(ty, test_labels_ref)

        for ep_idx in range(20):
            ep = ep_idx + 1
            trace = j["curves"][ep_idx]
            assert int(trace["epoch"]) == ep
            zv = vl[ep_idx].astype(np.float32)
            zv_shift = zv - zv.max(axis=1, keepdims=True)
            zy_shift = zv_shift[np.arange(len(vy)), vy]

            vnll_raw, vbrier_raw, verr_raw = per_example_losses(zv, vy, beta=1.0)
            beta_star = fit_beta_nll(zv_shift, zy_shift)

            oof_nll = np.empty(len(vy), dtype=np.float64)
            oof_br_nllfit = np.empty(len(vy), dtype=np.float64)
            oof_br_brfit = np.empty(len(vy), dtype=np.float64)
            for f_id in (0, 1):
                fit_m = folds != f_id
                eval_m = ~fit_m
                b_nll = fit_beta_nll(zv_shift[fit_m], zy_shift[fit_m])
                n_e, b_e, _ = per_example_losses(zv[eval_m], vy[eval_m], beta=b_nll)
                oof_nll[eval_m] = n_e
                oof_br_nllfit[eval_m] = b_e

                b_br = fit_beta_brier(zv_shift[fit_m], vy[fit_m])
                _, b_e2, _ = per_example_losses(zv[eval_m], vy[eval_m], beta=b_br)
                oof_br_brfit[eval_m] = b_e2

            zt = tl[ep_idx]
            tnll_cal, tbrier_cal, terr = per_example_losses(zt, ty, beta=beta_star)
            tnll_raw, _, _ = per_example_losses(zt, ty, beta=1.0)

            st_key = (rid, ep)
            sorted_oof = np.sort(oof_nll)
            panel_states[st_key] = {
                "rid": rid,
                "backbone": backbone,
                "recipe": recipe,
                "epoch": ep,
                "val_raw_nll": float(vnll_raw.mean()),
                "val_raw_nll_recorded": float(trace["val_loss"]),
                "val_raw_brier": float(vbrier_raw.mean()),
                "val_ts_nll": float(oof_nll.mean()),
                "val_ts_brier_nllfit": float(oof_br_nllfit.mean()),
                "val_ts_brier_brfit": float(oof_br_brfit.mean()),
                "val_err_pp": float(trace["val_err"]),
                "beta_star": float(beta_star),
                "val_ts_nll_trim1pct": float(sorted_oof[: max(1, int(round(0.99 * len(vy))))].mean()),
                "val_ts_nll_trim2pct": float(sorted_oof[: max(1, int(round(0.98 * len(vy))))].mean()),
                "val_ts_nll_cap5": float(np.minimum(oof_nll, 5.0).mean()),
                "test_err_pp": float(trace["test_err"]),
                "test_cal_nll": float(tnll_cal.mean()),
                "test_cal_brier": float(tbrier_cal.mean()),
                "test_raw_nll": float(tnll_raw.mean()),
            }

    all_states = list(panel_states.values())

    # 1. 2x2 + Trimmed Matrix across 3 scopes
    monitors = [
        ("raw_nll", "val_raw_nll"),
        ("raw_brier", "val_raw_brier"),
        ("ts_nll", "val_ts_nll"),
        ("ts_brier_nllfit", "val_ts_brier_nllfit"),
        ("ts_brier_brfit", "val_ts_brier_brfit"),
        ("ts_nll_trim1pct", "val_ts_nll_trim1pct"),
        ("ts_nll_trim2pct", "val_ts_nll_trim2pct"),
        ("ts_nll_cap5", "val_ts_nll_cap5"),
        ("error_latest", "val_err_pp"),
    ]

    def choose_state(states_sub: list[dict], m_name: str, m_col: str) -> dict:
        if m_name == "error_latest":
            return min(states_sub, key=lambda s: (s[m_col], -s["epoch"], s["rid"]))
        return min(states_sub, key=lambda s: (s[m_col], s["rid"], s["epoch"]))

    panel_2x2 = {}
    for scope in ("within_traj", "within_backbone_4", "cross_24"):
        panel_2x2[scope] = {}
        for m_name, m_col in monitors:
            if scope == "within_traj":
                by_r = defaultdict(list)
                for s in all_states:
                    by_r[s["rid"]].append(s)
                picks = [choose_state(v, m_name, m_col) for v in by_r.values()]
            elif scope == "within_backbone_4":
                by_b = defaultdict(list)
                for s in all_states:
                    by_b[s["backbone"]].append(s)
                picks = [choose_state(v, m_name, m_col) for v in by_b.values()]
            else:
                picks = [choose_state(all_states, m_name, m_col)]
            panel_2x2[scope][m_name] = {
                "test_err_pp": float(fmean(p["test_err_pp"] for p in picks)),
                "test_cal_nll": float(fmean(p["test_cal_nll"] for p in picks)),
                "test_cal_brier": float(fmean(p["test_cal_brier"] for p in picks)),
            }

    # 2. Matched-size M=4 Homogeneous vs Heterogeneous + Backbone Scaling (both Test Err & Cal NLL!)
    backbones = sorted({s["backbone"] for s in all_states})
    by_rid = defaultdict(list)
    for s in all_states:
        by_rid[s["rid"]].append(s)

    cand_best = {}
    for rid, st_list in by_rid.items():
        cand_best[rid] = {}
        for m_name, m_col in [("raw_nll", "val_raw_nll"), ("ts_nll", "val_ts_nll"),
                              ("raw_brier", "val_raw_brier"), ("ts_brier_nllfit", "val_ts_brier_nllfit"),
                              ("error_latest", "val_err_pp")]:
            p = choose_state(st_list, m_name, m_col)
            key_t = (p[m_col], -p["epoch"], p["rid"]) if m_name == "error_latest" else (p[m_col], p["rid"], p["epoch"])
            cand_best[rid][m_name] = (key_t, p["test_err_pp"], p["test_cal_nll"])

    def fast_pool_eval(cands: list[str], m_name: str) -> tuple[float, float]:
        w = min((cand_best[c][m_name] for c in cands), key=lambda x: x[0])
        return w[1], w[2]

    hh_mons = ["raw_nll", "ts_nll", "raw_brier", "ts_brier_nllfit", "error_latest"]
    panel_hh = {pt: {} for pt in ("within_1", "homo_4_same_backbone", "hetero_4_same_recipe", "hetero_4_mixed_recipe", "full_24")}
    panel_scaling = {kb: {} for kb in (1, 2, 3, 4, 6)}
    all_24_rids = sorted(by_rid.keys())

    for m_name in hh_mons:
        vals_1 = [fast_pool_eval([c], m_name) for c in all_24_rids]
        panel_hh["within_1"][m_name] = {"err": fmean(x[0] for x in vals_1), "cal_nll": fmean(x[1] for x in vals_1)}

        vals_h4 = [fast_pool_eval([f"{task}__{b}__{r}__s{seed}" for r in RECIPES_4], m_name) for b in backbones]
        panel_hh["homo_4_same_backbone"][m_name] = {"err": fmean(x[0] for x in vals_h4), "cal_nll": fmean(x[1] for x in vals_h4)}

        vals_hs = [fast_pool_eval([f"{task}__{b}__{r}__s{seed}" for b in bq], m_name)
                   for bq in combinations(backbones, 4) for r in RECIPES_4]
        panel_hh["hetero_4_same_recipe"][m_name] = {"err": fmean(x[0] for x in vals_hs), "cal_nll": fmean(x[1] for x in vals_hs)}

        vals_hm = [fast_pool_eval([f"{task}__{b}__{r}__s{seed}" for b, r in zip(bq, perm)], m_name)
                   for bq in combinations(backbones, 4) for perm in PERMS_24]
        panel_hh["hetero_4_mixed_recipe"][m_name] = {"err": fmean(x[0] for x in vals_hm), "cal_nll": fmean(x[1] for x in vals_hm)}

        w24 = fast_pool_eval(all_24_rids, m_name)
        panel_hh["full_24"][m_name] = {"err": w24[0], "cal_nll": w24[1]}

        for kb in (1, 2, 3, 4, 6):
            vals_k = [fast_pool_eval([f"{task}__{b}__{r}__s{seed}" for b in bsub for r in RECIPES_4], m_name)
                      for bsub in combinations(backbones, kb)]
            panel_scaling[kb][m_name] = {"err": fmean(x[0] for x in vals_k), "cal_nll": fmean(x[1] for x in vals_k)}

    return dict(task=task, seed=seed, split_meta=split_meta, panel_2x2=panel_2x2,
                panel_hh=panel_hh, panel_scaling=panel_scaling)


def task_bootstrap_ci(task_values: list[float], seed: int = 20261202, n_boot: int = 10000) -> dict:
    arr = np.asarray(task_values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.sort(arr[idx].mean(axis=1))
    return {
        "n_tasks": int(len(arr)),
        "mean": float(arr.mean()),
        "lo95": float(means[int(0.025 * n_boot)]),
        "hi95": float(means[int(0.975 * n_boot)]),
        "strict_neg": int(np.sum(arr < -1e-12)),
        "strict_pos": int(np.sum(arr > 1e-12)),
        "per_task": [float(x) for x in arr],
    }


def run_vision_3seed(runs_dir: Path, out_json: Path, workers: int = 15) -> None:
    jobs = [(str(runs_dir), t, s) for t in DOMAINS_10 for s in range(3)]
    t0 = perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        panel_out = list(pool.map(process_one_panel, jobs))
    print(f"Processed all 30 panels (720 runs, 14,400 states) in {perf_counter()-t0:.1f}s", flush=True)

    by_task = defaultdict(list)
    for po in panel_out:
        by_task[po["task"]].append(po)

    split_sizes = {t: by_task[t][0]["split_meta"] for t in DOMAINS_10}

    # Aggregate 2x2 across 3 seeds per task, then across 10 tasks
    monitors_all = ["raw_nll", "raw_brier", "ts_nll", "ts_brier_nllfit", "ts_brier_brfit",
                    "ts_nll_trim1pct", "ts_nll_trim2pct", "ts_nll_cap5", "error_latest"]
    summary_2x2 = {}
    for scope in ("within_traj", "within_backbone_4", "cross_24"):
        means_sc = {}
        task_vecs = {m: {"err": [], "cal_nll": [], "cal_brier": []} for m in monitors_all}
        per_task_sc = {}
        for t in DOMAINS_10:
            per_task_sc[t] = {}
            for m in monitors_all:
                e_t = fmean(p["panel_2x2"][scope][m]["test_err_pp"] for p in by_task[t])
                n_t = fmean(p["panel_2x2"][scope][m]["test_cal_nll"] for p in by_task[t])
                b_t = fmean(p["panel_2x2"][scope][m]["test_cal_brier"] for p in by_task[t])
                task_vecs[m]["err"].append(e_t)
                task_vecs[m]["cal_nll"].append(n_t)
                task_vecs[m]["cal_brier"].append(b_t)
                per_task_sc[t][m] = {"err": e_t, "cal_nll": n_t, "cal_brier": b_t}
        for m in monitors_all:
            means_sc[m] = {
                "test_err_pp": float(fmean(task_vecs[m]["err"])),
                "test_cal_nll": float(fmean(task_vecs[m]["cal_nll"])),
                "test_cal_brier": float(fmean(task_vecs[m]["cal_brier"])),
            }
        contrasts_sc = {}
        pairs_to_test = [
            ("raw_brier", "ts_nll"),
            ("raw_brier", "raw_nll"),
            ("ts_nll", "raw_nll"),
            ("ts_brier_nllfit", "ts_nll"),
            ("ts_brier_brfit", "ts_nll"),
            ("raw_brier", "ts_brier_nllfit"),
            ("raw_brier", "ts_brier_brfit"),
            ("ts_nll_trim1pct", "ts_nll"),
            ("ts_nll_trim2pct", "ts_nll"),
            ("ts_nll_cap5", "ts_nll"),
        ]
        for a, b in pairs_to_test:
            contrasts_sc[f"{a}_minus_{b}_err"] = task_bootstrap_ci(
                [ea - eb for ea, eb in zip(task_vecs[a]["err"], task_vecs[b]["err"])]
            )
            contrasts_sc[f"{a}_minus_{b}_cal_nll"] = task_bootstrap_ci(
                [na - nb for na, nb in zip(task_vecs[a]["cal_nll"], task_vecs[b]["cal_nll"])]
            )
            contrasts_sc[f"{a}_minus_{b}_cal_brier"] = task_bootstrap_ci(
                [ba - bb for ba, bb in zip(task_vecs[a]["cal_brier"], task_vecs[b]["cal_brier"])]
            )
        summary_2x2[scope] = {"means": means_sc, "paired_contrasts": contrasts_sc, "per_task": per_task_sc}

    # Aggregate Homo-vs-Hetero & Scaling across 3 seeds per task, then across 10 tasks
    hh_mons = ["raw_nll", "ts_nll", "raw_brier", "ts_brier_nllfit", "error_latest"]
    summary_hh = {}
    for pt in ("within_1", "homo_4_same_backbone", "hetero_4_same_recipe", "hetero_4_mixed_recipe", "full_24"):
        t_err = {m: [fmean(p["panel_hh"][pt][m]["err"] for p in by_task[t]) for t in DOMAINS_10] for m in hh_mons}
        t_nll = {m: [fmean(p["panel_hh"][pt][m]["cal_nll"] for p in by_task[t]) for t in DOMAINS_10] for m in hh_mons}
        summary_hh[pt] = {
            "means_err_pp": {m: float(fmean(t_err[m])) for m in hh_mons},
            "means_cal_nll": {m: float(fmean(t_nll[m])) for m in hh_mons},
            "raw_brier_minus_ts_nll_err": task_bootstrap_ci([a - b for a, b in zip(t_err["raw_brier"], t_err["ts_nll"])]),
            "raw_brier_minus_ts_nll_cal_nll": task_bootstrap_ci([a - b for a, b in zip(t_nll["raw_brier"], t_nll["ts_nll"])]),
            "ts_brier_minus_ts_nll_err": task_bootstrap_ci([a - b for a, b in zip(t_err["ts_brier_nllfit"], t_err["ts_nll"])]),
            "raw_brier_minus_raw_nll_err": task_bootstrap_ci([a - b for a, b in zip(t_err["raw_brier"], t_err["raw_nll"])]),
            "ts_nll_minus_raw_nll_err": task_bootstrap_ci([a - b for a, b in zip(t_err["ts_nll"], t_err["raw_nll"])]),
        }

    summary_scaling = {}
    for kb in (1, 2, 3, 4, 6):
        t_err = {m: [fmean(p["panel_scaling"][kb][m]["err"] for p in by_task[t]) for t in DOMAINS_10] for m in hh_mons}
        t_nll = {m: [fmean(p["panel_scaling"][kb][m]["cal_nll"] for p in by_task[t]) for t in DOMAINS_10] for m in hh_mons}
        summary_scaling[f"{kb}_backbones_{4*kb}_cands"] = {
            "means_err_pp": {m: float(fmean(t_err[m])) for m in hh_mons},
            "means_cal_nll": {m: float(fmean(t_nll[m])) for m in hh_mons},
            "raw_brier_minus_ts_nll_err": task_bootstrap_ci([a - b for a, b in zip(t_err["raw_brier"], t_err["ts_nll"])]),
            "raw_brier_minus_ts_nll_cal_nll": task_bootstrap_ci([a - b for a, b in zip(t_nll["raw_brier"], t_nll["ts_nll"])]),
        }

    payload = dict(panel_results=panel_out, split_sizes=split_sizes, vision_3seed_2x2=summary_2x2,
                   vision_3seed_homo_vs_hetero=summary_hh, vision_3seed_backbone_scaling=summary_scaling)
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"Saved full 3-seed Vision analyses to {out_json}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_vision_3seed(args.runs, args.output, args.workers)
