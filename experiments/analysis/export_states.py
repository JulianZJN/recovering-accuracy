"""Export checkpoint metrics and the recorded fixed-pool winners."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from pool_scores import ANCHORS, METHODS, TASKS, losses, nll_beta_log
from pool_inputs import vision_artifacts


WINNERS = ANCHORS[:4]
VAL_KEYS = dict(zip(METHODS, (
    "raw_nll", "raw_brier", "ts_nll_oof", "ts_brier_oof_same_beta", "val_err_pp",
    "mix2f_nll", "berta_mix_nll", "insample_ts_wide",
)))
TEST_KEYS = dict(err="test_err_pp", cal_nll="cal_nll", cal_brier="cal_brier",
                 berta_nll="berta_nll", berta_brier="berta_brier")
VISION_ID = ("task", "seed", "backbone", "recipe", "epoch")
LLM_ID = ("task", "seed", "model", "lr", "rank", "step")
STATE_FIELDS = (
    "state_id", "n_val", "n_test", "K", "K_min_val", "K_min_test", "K_max_test",
    "raw_nll", "raw_brier", "val_err_pp", "ts_nll_oof", "ts_brier_oof_same_beta",
    "mix2f_nll", "insample_ts_wide", "berta_mix_nll",
    "ts_nll_oof_wide", "insample_ts_narrow",
    "beta_fold0", "beta_fold1", "beta_star_narrow", "beta_wide",
    "beta_fold0_at_20", "beta_fold1_at_20", "beta_star_narrow_at_20", "any_narrow_beta_at_20",
    "n_val_errors", "val_wrong_mean_ts_nll_oof", "val_correct_mean_ts_nll_oof",
    "val_max_ts_nll_oof", "val_top1pct_mean_ts_nll_oof", "val_top1pct_n",
    "test_err_pp", "cal_nll", "cal_brier", "test_raw_nll", "berta_nll", "berta_brier",
)
EXAMPLE_FIELDS = (
    "domain", "task", "seed", "winner_method", "state_id", "epoch", "step",
    "split", "example_index", "label", "correct", "fold", "K", "beta", "ts_nll", "ts_brier",
)


def load(path):
    return json.loads(path.read_text())


def validation(logits, y, folds, *, fit_narrow=None, saved=None):
    z = logits.astype(np.float64, copy=True)
    z -= z.max(axis=1, keepdims=True)
    raw, raw_br, err = losses(z, y)
    if saved is None:
        def narrow(x, target):
            return fit_narrow(x, x[np.arange(len(target)), target])
        betas = [narrow(z[folds != f], y[folds != f]) for f in (0, 1)]
        deployment = narrow(z, y)
    else:
        betas = saved["held_fold_betas"]
        deployment = saved["beta_star"]

    oof, oof_br, mixed, wide_oof = np.empty((4, len(y)))
    for f, beta in enumerate(betas):
        hold = folds == f
        oof[hold], oof_br[hold], _ = losses(z[hold], y[hold], beta)
        mixed[hold] = losses(z[hold], y[hold], beta, int((~hold).sum()))[0]
        wide_fold = nll_beta_log(z[~hold], y[~hold])
        wide_oof[hold] = losses(z[hold], y[hold], wide_fold)[0]
    wide = nll_beta_log(z, y)
    insample_wide = losses(z, y, wide)[0].mean()
    insample_narrow = losses(z, y, deployment)[0].mean()
    berta = losses(z, y, wide, len(y))[0].mean()
    top_n = max(1, round(.01 * len(y)))
    at_cap = [int(beta >= 20.) for beta in (*betas, deployment)]
    val_K = np.isfinite(z).sum(axis=1)
    metrics = dict(
        n_val=len(y), K=int(val_K.max()), K_min_val=int(val_K.min()),
        raw_nll=raw.mean(), raw_brier=raw_br.mean(), val_err_pp=100*err.mean(),
        ts_nll_oof=oof.mean(), ts_brier_oof_same_beta=oof_br.mean(), mix2f_nll=mixed.mean(),
        insample_ts_wide=insample_wide, berta_mix_nll=berta, ts_nll_oof_wide=wide_oof.mean(),
        insample_ts_narrow=insample_narrow, beta_fold0=betas[0], beta_fold1=betas[1],
        beta_star_narrow=deployment, beta_wide=wide, beta_fold0_at_20=at_cap[0],
        beta_fold1_at_20=at_cap[1], beta_star_narrow_at_20=at_cap[2], any_narrow_beta_at_20=max(at_cap),
        n_val_errors=int(err.sum()), val_wrong_mean_ts_nll_oof=oof[err].mean() if err.any() else None,
        val_correct_mean_ts_nll_oof=oof[~err].mean() if (~err).any() else None,
        val_max_ts_nll_oof=oof.max(), val_top1pct_mean_ts_nll_oof=np.partition(oof,-top_n)[-top_n:].mean(),
        val_top1pct_n=top_n,
    )
    return metrics, (y, ~err, folds, val_K, np.asarray(betas)[folds], oof, oof_br)


def test(z, y, metrics):
    beta = metrics["beta_star_narrow"]
    nll, brier, wrong = losses(z, y, beta)
    raw, _, _ = losses(z, y)
    wide, wide_br, _ = losses(z, y, metrics["beta_wide"], metrics["n_val"])
    K = np.isfinite(z).sum(axis=1)
    values = dict(n_test=len(y), K_min_test=int(K.min()), K_max_test=int(K.max()),
                  test_err_pp=100*wrong.mean(), cal_nll=nll.mean(), cal_brier=brier.mean(),
                  test_raw_nll=raw.mean(), berta_nll=wide.mean(), berta_brier=wide_br.mean())
    return values, (y, ~wrong, np.full(len(y), -1), K, np.full(len(y), beta), nll, brier)


def example_rows(domain, identity, state_id, methods, val, test_rows):
    epoch, step = identity.get("epoch"), identity.get("step")
    for split, values in (("validation", val), ("test", test_rows)):
        for i, (label, correct, fold, K, beta, nll, brier) in enumerate(zip(*values, strict=True)):
            for method in methods:
                yield (domain, identity["task"], identity["seed"], method, state_id, epoch, step,
                       split, i, label, int(correct), fold, K, beta, nll, brier)


def winners(panel, scope):
    by_state = defaultdict(list)
    for method in WINNERS:
        state, = panel["comparison"][scope][method]["picks"]
        by_state[tuple(state)].append(method)
    return by_state


def vision_panel(arg):
    from archive_scores import fit_beta_nll, split_folds
    root, panel = arg
    task, seed = panel["task"], panel["seed"]
    choose = winners(panel, "cross_24")
    paths = vision_artifacts(root, task, seed)
    assert len(paths) == len({p.name for p in paths}) == 24
    rows, examples = [], []
    for path in paths:
        metadata = load(path)
        state_id = metadata["run_id"]
        with np.load(path.with_name(state_id+".logits.npz")) as data:
            zv, yv, zt, yt = (data[k] for k in ("val_logits","val_labels","test_logits","test_labels"))
        folds = split_folds(yv)
        for index, trace in enumerate(metadata["curves"]):
            epoch = trace["epoch"]
            assert epoch == index+1
            identity = dict(task=task, seed=seed, backbone=metadata["backbone"], recipe=metadata["recipe"], epoch=epoch)
            val, val_ex = validation(zv[index], yv, folds, fit_narrow=fit_beta_nll)
            tst, test_ex = test(zt[index], yt, val)
            # Preserve Table 1's errors from the original run before logits were archived.
            val["val_err_pp"], tst["test_err_pp"] = trace["val_err"], trace["test_err"]
            rows.append(dict(identity, state_id=state_id, **val, **tst))
            if (state_id, epoch) in choose:
                examples.extend(example_rows("vision", identity, state_id, choose[state_id, epoch], val_ex, test_ex))
    assert len(rows) == 480
    return rows, examples


def llm_split(path, ids, role):
    rows = defaultdict(dict)
    support = set(ids)
    with path.open() as stream:
        for line in stream:
            r = json.loads(line)
            step, ident = r["step"], r["id"]
            if step == 0:
                continue
            assert r["split"] == role and step in range(32, 513, 32)
            assert ident in support and ident not in rows[step]
            rows[step][ident] = (r["option_logprobs"], r["gold"])
    assert len(rows) == 16 and all(set(r) == support for r in rows.values())
    return rows


def options(rows, ids):
    xx, yy = zip(*(rows[k] for k in ids), strict=True)
    z = np.full((len(xx), max(map(len, xx))), -np.inf)
    for i, opt in enumerate(xx):
        z[i, :len(opt)] = opt
    return z, np.asarray(yy)


def llm_panel(arg):
    from archive_scores import split_folds
    panel, items, folders, ids = arg
    task, seed = panel["task"], panel["seed"]
    choose = winners(panel, "cross_16")
    rows, examples = [], []
    for state_id, info in sorted(items.items()):
        path = folders[state_id]
        val_rows = llm_split(path/"validation.jsonl", ids["val"], "val")
        # The roster and exported winners were fixed before this read.
        test_rows = llm_split(path/"heldout.opaque.jsonl", ids["test"], "test")
        p, scores = info["identity"], info["scores"]
        for step in sorted(val_rows):
            zv, yv = options(val_rows[step], ids["val"])
            zt, yt = options(test_rows[step], ids["test"])
            identity = dict(task=task, seed=seed, model=p["model"], lr=p["lr"], rank=p["rank"], step=step)
            val, val_ex = validation(zv, yv, split_folds(yv), saved=scores["beta_curve"][str(step)])
            for canonical, dest in (("raw_NLL","raw_nll"),("brier","raw_brier"),("xfit_TS_NLL","ts_nll_oof"),("error_pp","val_err_pp")):
                value = scores["curves"][canonical][str(step)]
                np.testing.assert_allclose(val[dest], value, rtol=2e-6, atol=2e-7)
                val[dest] = value
            tst, test_ex = test(zt, yt, val)
            rows.append(dict(identity, state_id=state_id, **val, **tst))
            if (state_id, step) in choose:
                examples.extend(example_rows("llm", identity, state_id, choose[state_id, step], val_ex, test_ex))
    assert len(rows) == 256
    return rows, examples


def audit_panel(domain, panel, rows):
    step = "epoch" if domain == "vision" else "step"
    scope = "cross_24" if domain == "vision" else "cross_16"
    by_key = {(row["state_id"], int(row[step])): row for row in rows}
    assert len(by_key) == len(rows)
    summary = {}
    for method, stored in panel["comparison"][scope].items():
        state, = stored["picks"]
        actual = summary[method] = {metric: float(by_key[tuple(state)][TEST_KEYS[metric]]) for metric in stored["means"]}
        np.testing.assert_allclose(list(actual.values()), list(stored["means"].values()), rtol=0, atol=1e-10)
        key = VAL_KEYS[method]
        v = float(by_key[tuple(state)][key])
        assert all(float(r[key]) >= v-1e-10 for r in rows), (domain, panel["task"], panel["seed"], method)
    return summary


def generate(args):
    args.out.mkdir(parents=True, exist_ok=True)
    report = load(args.selection_summary)[args.domain]
    panels = sorted(report["panels"], key=lambda p: (p["task"], p["seed"]))
    if args.domain == "vision":
        assert {(p["task"],p["seed"]) for p in panels} == {(task,seed) for task in TASKS for seed in range(3)}
        fn, calls = vision_panel, [(args.root,p) for p in panels]
        ids = VISION_ID
    else:
        from score_inputs import split_ids
        valid = load(args.root/"candidate_score_archive.json")["mc"]["validation"]
        folders = {p.name.rsplit("__attempt",1)[0]:p for p in (args.root/"candidates").iterdir()}
        by_panel = defaultdict(dict)
        for c, v in valid.items():
            q = v["identity"]
            by_panel[q["task"],q["seed"]][c] = v
        if args.language_splits is None:
            raise ValueError("Supply --language-splits for the language archive.")
        data_ids = split_ids(args.language_splits)
        assert set(folders) == set(valid) and len(valid) == 288 and len(by_panel) == 18
        fn, calls = llm_panel, [(p,by_panel[p["task"],p["seed"]],folders,data_ids[p["task"]]) for p in panels]
        ids = LLM_ID
    stem = args.domain
    states = args.out/(stem+"_states_3seed.csv.gz")
    examples = args.out/(stem+"_examples.csv.gz")
    paths = [p.with_suffix(".part") for p in (states,examples)]
    all_scores = []
    with gzip.open(paths[0],"wt",newline="",compresslevel=5) as s, gzip.open(paths[1],"wt",newline="",compresslevel=5) as e:
        sw, ew = csv.DictWriter(s, (*ids,*STATE_FIELDS)), csv.writer(e)
        sw.writeheader()
        ew.writerow(EXAMPLE_FIELDS)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i,(panel,(rows,example_data)) in enumerate(zip(panels,pool.map(fn,calls), strict=True),1):
                all_scores.append(audit_panel(args.domain,panel,rows))
                sw.writerows(rows)
                ew.writerows(example_data)
                print(f"{stem} {i}/{len(panels)} {panel['task']} seed={panel['seed']}",flush=True)
    scope = "cross_24" if stem=="vision" else "cross_16"
    for m,values in report["summary"][scope]["methods"].items():
        for key, v in values.items():
            np.testing.assert_allclose(fmean(p[m][key] for p in all_scores),v,rtol=0,atol=1e-10)
    for src, dst in zip(paths, (states,examples)):
        src.replace(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain",choices=("vision","llm"))
    parser.add_argument("root",type=Path)
    parser.add_argument("selection_summary",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--language-splits", type=Path)
    parser.add_argument("--workers",type=int,required=True)
    generate(parser.parse_args())
