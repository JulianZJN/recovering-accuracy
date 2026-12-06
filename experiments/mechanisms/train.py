"""Authorized WD, CIFAR sample-size, and CIFAR scratch workers."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

from datasets import Dataset, DatasetDict
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from scipy.special import logsumexp
import matched_vision


def calibrated_metrics(logits, labels, beta):
    """Use -inf for padded options; retain the unscaled classifier and its ties."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    if z.ndim != 2 or not len(z) or y.shape != (len(z),) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Expected nonempty logits and integer labels")
    if (not np.isfinite(beta) or beta < 0 or np.any(np.isnan(z) | np.isposinf(z))
            or np.any(y < 0) or np.any(y >= z.shape[1])
            or not np.all(np.isfinite(z[np.arange(len(z)), y]))):
        raise ValueError("Invalid inverse temperature, logits or gold options")
    valid = np.isfinite(z)
    chosen = np.argmax(z, axis=1)
    hit = chosen == y
    rows = np.arange(len(y))
    centered = np.where(valid, z - z[rows, chosen, None], 0.)
    scaled = np.where(valid, beta * centered, -np.inf)
    log_p = scaled - logsumexp(scaled, axis=1, keepdims=True)
    p = np.exp(log_p)
    confidence = p[rows, chosen]
    bins = np.minimum((15 * confidence).astype(np.intp), 14)
    ece = np.abs(np.bincount(bins, weights=hit-confidence, minlength=15)).sum() / len(y)
    p[rows, y] -= 1.
    return dict(cal_NLL=float(-log_p[rows, y].mean()),
                cal_Brier=float(np.square(p).sum(axis=1).mean()), cal_ECE=float(ece),
                test_error_pp=float(100 * np.count_nonzero(~hit) / len(y)))


def load(path):
    return json.loads(path.read_text())


def indices_hash(x):
    return sha256(np.asarray(x, dtype="<i8").tobytes()).hexdigest()


def read_curves(path):
    with path.open(newline="") as f:
        return {int(r["epoch"]): r for r in csv.DictReader(f)}


def select(curve, time_key):
    columns = {
        "raw_NLL": "val_nll", "normalized_NLL": "val_normalized_nll",
        "scale_frozen_ep1": "val_scale_frozen_ep1", "xfit_TS_NLL": "val_xfit_TS_NLL",
        "Brier": "val_brier", "error_earliest": "val_error_pct",
    }
    picks = {key: min(curve, key=lambda r: (r[col], r[time_key]))[time_key] for key, col in columns.items()}
    picks["error_then_latest"] = min(curve, key=lambda r: (r["val_error_pct"], -r[time_key]))[time_key]
    picks["cap"] = curve[-1][time_key]
    return picks


def wd(a):
    a.arm, a.tau, a.epochs, a.pilot = "CE_head10x", 0.1, 2 if a.smoke else 20, a.smoke
    if a.wd not in (.0, .1, .3):
        raise ValueError("Select a weight-decay intervention from 0, 0.1, 0.3.")
    support = matched_vision.fixed_pool.load_raw_dataset(a.task, None, datasets=matched_vision.load_from_disk(a.data))
    n_test = len(support[5])
    if n_test == len(support[3]):
        raise ValueError("The test capture needs a distinct validation support size.")
    original_collect = matched_vision.collect
    captured = []

    def collect(model, loader):
        z, y = original_collect(model, loader)
        if not a.smoke and len(loader.dataset) == n_test:
            captured.append((z, y))
        return z, y

    matched_vision.collect = collect
    try:
        matched_vision.train(a)
    finally:
        matched_vision.collect = original_collect
    source = load(a.out/"summary.json")
    curve = read_curves(a.out/"runs.csv")
    returns = source["checkpoint_policies"]
    t_raw, cap = (returns[m]["epoch"] for m in ("raw_NLL", "cap"))
    with np.load(a.out/"validation.npz", allow_pickle=False) as f:
        z, y = f["logits"], f["labels"]
    loss = lambda t: calibrated_metrics(z[t-1], y, float(curve[t]["beta_star"]))["cal_NLL"]
    delta = loss(cap)-loss(t_raw)
    b = float(curve[cap]["val_nll"])-float(curve[t_raw]["val_nll"])-delta
    calibrated = {}
    if not a.smoke:
        epochs = sorted({result["epoch"] for result in returns.values()})
        for ep, (z, y) in zip(epochs, captured, strict=True):
            actual = matched_vision.metrics(z, y)["error_pct"]
            original = next(r["error_pct"] for r in returns.values() if r["epoch"] == ep)
            if abs(actual-original) > 1e-9:
                raise ValueError("WD test capture did not match the original replay")
            beta = float(curve[ep]["beta_star"])
            calibrated[ep] = dict(beta_star=beta, **calibrated_metrics(z, y, beta))
    return dict(wd=a.wd, training_seconds=float(curve[max(curve)]["training_seconds"]),
                validation_curves=curve, selected=returns, calibrated_test=calibrated,
                diagnostic=dict(t_raw=t_raw, cap=cap, early=t_raw < cap, B=b, delta_L_star=delta,
                                B_gt_delta_L_star=b > delta if t_raw < cap else None),
                cap_accuracy_pp=100-returns["cap"]["error_pct"],
                raw_NLL_penalty_pp=returns["raw_NLL"]["error_pct"]-returns["cap"]["error_pct"])


def cifar_source(root, n, receipt):
    if (root/"dataset_dict.json").is_file():
        data = matched_vision.load_from_disk(str(root))
        tr, te = data["train"], data["test"]
    else:
        tr = Dataset.from_file(str(root/"cifar100-train.arrow"))
        te = Dataset.from_file(str(root/"cifar100-test.arrow"))
    _, base, _, val, _, test, classes, im, lab = matched_vision.fixed_pool.load_raw_dataset(
        "cifar100", None, datasets=DatasetDict(train=tr, test=te))
    expected = load(receipt)["splits"]
    for name, idx in (("train", base), ("val", val), ("test", test)):
        if expected[name]["indices_sha256"] != indices_hash(idx) or expected[name]["size"] != len(idx):
            raise ValueError(f"CIFAR-100 {name} does not match the fixed-pool split")
    labels = np.asarray(tr[lab], dtype=np.int64)
    selected = base
    for level in (10000, 45000):
        if n >= level:
            remaining = np.setdiff1d(np.arange(len(tr)), np.union1d(val, selected))
            extra = matched_vision.fixed_pool.stratified_subsample(labels[remaining], level-len(selected), seed=20261202+level)
            selected = np.sort(np.concatenate((selected, remaining[extra])))
    if not (len(selected) == n and len(val) == 1000 and len(tr) == 50000 and len(te) == 10000
            and not np.intersect1d(selected, val).size):
        raise ValueError("Invalid nested CIFAR-100 selection")
    return tr, selected, val, te, test, classes, im, lab


def record(state, z, y, ref_gamma, step, epoch, elapsed):
    m = matched_vision.metrics(z, y)
    xfit, beta = matched_vision.temperature_summary(z.astype(np.float64), y)
    gamma = float(np.linalg.norm(z-z.mean(axis=1, keepdims=True), axis=1).mean())
    ratio = (ref_gamma if ref_gamma is not None else gamma)/gamma if gamma > 0 else 0.
    normalized = matched_vision.normalized_logits(torch.from_numpy(z), .1).numpy()
    return dict(step=step, epoch=epoch, checkpoint=state.name, training_seconds=elapsed,
                val_NLL_cal=calibrated_metrics(z, y, beta)["cal_NLL"], beta_star=beta,
                centered_gamma=gamma, val_xfit_TS_NLL=xfit,
                val_normalized_nll=matched_vision.metrics(normalized, y)["nll"],
                val_scale_frozen_ep1=matched_vision.metrics(z*ratio, y)["nll"],
                **{f"val_{k}": v for k, v in m.items()})


def vision(a):
    tr, train_i, val_i, te, test_i, classes, im, lab = cifar_source(a.data, a.n, a.split)
    matched_vision.fixed_pool.set_seed(a.seed)
    model, opt, keys, train_tf, eval_tf, _ = matched_vision.make_model(a, classes, {"path": str(a.weights)})
    epochs, bs = 20, 32

    def loader(ds, idx, tf, size, shuffle=False):
        return DataLoader(matched_vision.fixed_pool.TransformedDataset(ds, idx, tf, im, lab), batch_size=size, shuffle=shuffle,
                          num_workers=3, persistent_workers=True, pin_memory=True)

    tl, vl, el = loader(tr, train_i, train_tf, bs, True), loader(tr, val_i, eval_tf, 64), loader(te, test_i, eval_tf, 64)
    per_epoch = len(tl)
    small = math.ceil(2000/bs)
    exact = a.matched_steps
    logits_only = exact
    total = epochs*(small if exact else per_epoch)
    warm = small if exact else per_epoch
    matched = {small*e for e in range(1, epochs+1)} if a.n > 2000 else set()
    lr = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: (step+1)/warm if step < warm
          else .5*(1+math.cos(math.pi*(step-warm)/max(1, total-warm))))
    cap = min(80, total) if a.smoke else total
    curve, epoch_rows, matched_rows = [], [], []
    step = 0
    train_seconds, warm_offset = 0., None
    ref_gamma, match_gamma = None, None
    for e in range(1, epochs+1):
        model.train()
        started = perf_counter()
        for j, (x, y) in enumerate(tl, 1):
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x).float(), y, label_smoothing=.1 if a.arm == "LS_0.1" else 0.)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at step {step+1}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            lr.step()
            step += 1
            if step == 8:
                torch.cuda.synchronize()
                warm_offset = train_seconds + perf_counter()-started
            qual = (j == per_epoch if not exact else step in matched) or step == cap
            if qual or (step in matched and not a.smoke):
                torch.cuda.synchronize()
                train_seconds += perf_counter()-started
                state = a.out/f"step_{step:06d}.pt"
                if not logits_only or step == cap:
                    matched_vision.save_state(state, model, keys)
                z, labels = matched_vision.collect(model, vl)
                row = record(state, z, labels, ref_gamma, step, e, train_seconds)
                if logits_only:
                    test_z, test_y = matched_vision.collect(model, el)
                    name = f"step_{step:06d}.npz"
                    path = a.out/name
                    with path.with_suffix(".partial").open("wb") as f:
                        np.savez_compressed(f, val_logits=z, val_labels=labels, test_logits=test_z, test_labels=test_y)
                    path.with_suffix(".partial").replace(path)
                    row.update(logits=name, checkpoint=state.name if step == cap else None)
                if ref_gamma is None and qual:
                    ref_gamma = row["centered_gamma"]
                curve.append(row)
                if qual:
                    epoch_rows.append(row)
                if step in matched or (a.n == 2000 and qual):
                    if match_gamma is None:
                        match_gamma = row["centered_gamma"]
                    scale = match_gamma/row["centered_gamma"] if row["centered_gamma"] > 0 else 0.
                    matched_rows.append(dict(row, val_scale_frozen_ep1=matched_vision.metrics(z*scale, labels)["nll"]))
                print(json.dumps(row), flush=True)
                model.train()
                started = perf_counter()
            if step == cap:
                break
        if step == cap:
            break
    if step != cap or (not a.smoke and len(epoch_rows) != epochs):
        raise ValueError("Incomplete CIFAR epoch/step coverage")
    by_step = {r["step"]: r for r in curve}
    schedule_results = {"matched_schedule" if exact else "fixed_epoch": select(epoch_rows, "step")}
    if matched_rows and not a.smoke and not exact:
        if {r["step"] for r in matched_rows} != {small*e for e in range(1, epochs+1)}:
            raise ValueError("Incomplete equal-update CIFAR comparison")
        schedule_results["equal_updates"] = select(matched_rows, "step")
    matched_vision.put_json(a.out/"validation_choices.json", schedule_results)
    returns = {}
    for s in sorted({s for group in schedule_results.values() for s in group.values()}):
        if logits_only:
            with np.load(a.out/by_step[s]["logits"], allow_pickle=False) as saved:
                z, y = saved["test_logits"], saved["test_labels"]
        else:
            matched_vision.load_state(a.out/by_step[s]["checkpoint"], model, keys)
            z, y = matched_vision.collect(model, el)
        beta = by_step[s]["beta_star"]
        returns[s] = dict(beta_star=beta, **calibrated_metrics(z, y, beta))
    return dict(n_train=a.n, n_val=len(val_i), n_test=len(test_i), total_updates=total,
                actual_updates=step, epochs=1 if exact else epochs, updates_per_epoch=per_epoch,
                warmup_updates=warm, visits_by_training=max(1, math.ceil(step/per_epoch)),
                train_seconds=train_seconds, train_seconds_per_update=train_seconds/step,
                steady_seconds_per_update=(train_seconds-warm_offset)/(step-8) if step > 8 else None,
                split_hashes=dict(train=indices_hash(train_i), val=indices_hash(val_i), test=indices_hash(test_i)),
                validation=curve, matched_validation=matched_rows, picks=schedule_results, calibrated_test=returns,
                storage="val/test logits at reports; FP32 weights at cap only" if logits_only else "weights at reports")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("wd", "scale", "smoothing"))
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--recipe", default="full")
    p.add_argument("--task", default="cifar100")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arm", default="CE_head10x")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", type=Path)
    p.add_argument("--n", type=int)
    p.add_argument("--wd", type=float)
    p.add_argument("--matched-steps", action="store_true")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.matched_steps and (a.stage != "scale" or a.n != 45000 or a.smoke):
        p.error("Matched schedule is the non-smoke 45k CIFAR scale arm")
    if a.stage == "scale" and (a.n not in (2000, 10000, 45000) or not a.split):
        p.error("CIFAR scale runs require an official split receipt and n=2000, 10000, or 45000.")
    a.split_receipt = a.split
    a.out.mkdir(parents=True, exist_ok=False)
    if a.stage == "smoothing":
        a.epochs, a.tau, a.pilot = 2 if a.smoke else 20, 0.1, a.smoke
        matched_vision.train(a)
        return
    origin = perf_counter()
    result = wd(a) if a.stage == "wd" else vision(a)
    matched_vision.put_json(a.out/"mechanism_result.json", dict(result, stage="matched" if a.matched_steps else a.stage,
                 task=a.task, model=a.model, recipe=a.recipe,
                 arm=a.arm, seed=a.seed, smoke=a.smoke, elapsed_seconds=perf_counter()-origin,
                 gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    main()
