"""Train one matched vision trajectory and evaluate its selected checkpoints."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
import timm
import torch
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pools"))
import vision as fixed_pool


MODELS = {
    "dinov3_vit_b": "vit_base_patch16_dinov3.lvd1689m",
    "dinov3_convnext_b": "convnext_base.dinov3_lvd1689m",
    "siglip2_b": "vit_base_patch16_siglip_224.v2_webli",
    "pe_core_b": "vit_pe_core_base_patch16_224.fb",
}
TASKS = ("dtd", "dermamnist", "eurosat", "cars")
ARMS = ("CE_head10x", "CE_head1x", "LS_0.1", "LogitNorm")


def put_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def normalized_logits(logits, tau):
    logits = logits.float()
    return F.normalize(logits, p=2, dim=-1, eps=1e-7) / tau


def metrics(logits, labels):
    logits = logits.astype(np.float64)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    p = softmax(logits, axis=-1)
    chosen = p.argmax(axis=-1)
    hit = chosen == labels
    conf = p.max(axis=-1)
    bin_id = np.minimum((conf * 15).astype(int), 14)
    ece = sum(abs(np.sum((hit - conf)[bin_id == b])) for b in range(15)) / len(labels)
    rows = np.arange(len(labels))
    return {"nll": float((logsumexp(logits, axis=-1) - logits[rows, labels]).mean()),
            "error_pct": float(100 * (1 - hit.mean())), "ece": float(ece),
            "brier": float((1 + (p * p).sum(axis=-1) - 2 * p[rows, labels]).mean())}


def fit_beta(z, y):
    zy = z[np.arange(len(y)), y]
    objective = lambda beta: float((logsumexp(beta * z, axis=-1) - beta * zy).mean())
    result = minimize_scalar(objective, bounds=(0., 20.), method="bounded")
    return min((0., float(result.x), 20.), key=objective)


def temperature_summary(z, y):
    fold = np.zeros(len(y), dtype=bool)
    for i, cls in enumerate(np.unique(y)):
        fold[np.flatnonzero(y == cls)[i % 2::2]] = True
    if fold.all() or not fold.any():
        raise ValueError("Temperature calibration requires two nonempty validation folds")
    loss = np.empty(len(y))
    for heldout in (fold, ~fold):
        beta = fit_beta(z[~heldout], y[~heldout])
        tz = beta * z[heldout]
        loss[heldout] = logsumexp(tz, axis=-1) - tz[np.arange(len(tz)), y[heldout]]
    return float(loss.mean()), fit_beta(z, y)


def make_model(a, classes, pin):
    name = MODELS[a.model]
    if Path(pin["path"]).suffix != ".safetensors":
        raise ValueError("The model loader requires an explicit .safetensors path")
    kwargs = {"img_size": 224} if a.model == "dinov3_vit_b" else {}
    model = timm.create_model(name, pretrained=True, num_classes=classes,
                              pretrained_cfg_overlay={"file": pin["path"], "source": ""}, **kwargs)
    train_tf, eval_tf, _ = fixed_pool.build_transforms(model)
    head = model.get_classifier()
    head_ids = {id(p) for p in head.parameters()}
    head_name = next(n for n, mod in model.named_modules() if mod is head)
    if not head_ids or not head_name:
        raise ValueError("Missing classifier for head LR intervention")
    if a.recipe == "lora":
        layers = sorted({n.split(".")[-1] for n, mod in model.named_modules()
                         if isinstance(mod, nn.Linear) and not (n == head_name or n.startswith(head_name + "."))})
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=.05,
                                                target_modules=layers, modules_to_save=[head_name],
                                                bias="none"))
        base_lr, wd = 2e-4, 1e-2
    else:
        base_lr, wd = 1e-4, 5e-2
    model.to("cuda")
    if a.recipe == "lora":
        head_train = {id(p) for n, p in model.named_parameters()
                      if p.requires_grad and ".modules_to_save." in n}
    else:
        head_train = {id(p) for p in head.parameters()}
    params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    trunk = [p for _, p in params if id(p) not in head_train]
    heads = [p for _, p in params if id(p) in head_train]
    if not trunk or not heads:
        raise ValueError("Classifier and trunk must be independently trainable")
    if getattr(a, "wd", None) is not None:
        wd = a.wd
    mult = 1 if a.arm == "CE_head1x" else 10
    opt = torch.optim.AdamW([{"params": trunk, "lr": base_lr},
                             {"params": heads, "lr": base_lr * mult}], weight_decay=wd)
    keys = [n for n, _ in params] if a.recipe == "lora" else list(model.state_dict())
    return model, opt, keys, train_tf, eval_tf, {"base_lr": base_lr, "head_mult": mult, "wd": wd}


@torch.inference_mode()
def collect(model, loader):
    model.eval()
    chunks, labels = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x.to("cuda", non_blocking=True))
        chunks.append(logits.float().cpu())
        labels.append(y)
    return torch.cat(chunks).numpy(), torch.cat(labels).numpy()


def save_state(path, model, keys):
    state = model.state_dict()
    torch.save({k: state[k].detach().cpu() for k in keys}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)


def load_state(path, model, keys):
    state = torch.load(path, map_location="cpu", weights_only=True)
    apply_state(state, model, keys)
    return state


def apply_state(state, model, keys):
    if state.keys() != set(keys):
        raise ValueError("Checkpoint parameter coverage mismatch")
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or set(result.missing_keys) & state.keys():
        raise ValueError("Checkpoint parameter load mismatch")


def train(a):
    pin = {"path": str(a.weights)}
    data = {"path": str(a.data)}
    raw = fixed_pool.load_raw_dataset(a.task, None, datasets=load_from_disk(a.data))
    tr, ti, va, vi, te, ei, classes, im, lab = raw
    split_names = ("train", "val", "test")
    full_splits = {name: {"n": len(idx),
                          "indices_sha256": hashlib.sha256(np.asarray(idx, dtype="<i8").tobytes()).hexdigest()}
                   for name, idx in zip(split_names, (ti, vi, ei))}
    if a.split_receipt:
        expected = json.loads((a.split_receipt / f"{a.task}.json").read_text())["splits"]
        if any(expected[k]["indices_sha256"] != full_splits[k]["indices_sha256"]
               or expected[k]["size"] != full_splits[k]["n"] for k in split_names):
            raise ValueError("Benchmark splits differ from the fixed-pool partitions")
    elif not a.pilot:
        raise ValueError("Full trajectories require the fixed-pool split metadata")
    if a.pilot:
        rng = np.random.default_rng(17)
        ti, vi, ei = [np.sort(rng.choice(ids, min(len(ids), 128), replace=False)) for ids in (ti, vi, ei)]
    fixed_pool.set_seed(a.seed)
    model, opt, keys, train_tf, eval_tf, hp = make_model(a, classes, pin)
    checked_weight = opt.param_groups[-1]["params"][0]
    initial_weight = checked_weight.detach().clone()

    def loader(ds, idx, tf, batch, shuffle=False):
        return DataLoader(fixed_pool.TransformedDataset(ds, idx, tf, im, lab), batch_size=batch, shuffle=shuffle,
                          num_workers=a.workers, persistent_workers=a.workers > 0, pin_memory=True)

    tr_loader = loader(tr, ti, train_tf, 32, shuffle=True)
    val_loader = loader(va, vi, eval_tf, 64)
    test_loader = loader(te, ei, eval_tf, 64)
    warmup = len(tr_loader)

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, a.epochs * len(tr_loader) - warmup)
        return .5 * (1 + math.cos(math.pi * min(1., progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    torch.cuda.reset_peak_memory_stats()
    manifest = {"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                "versions": {p: importlib.metadata.version(p) for p in
                             ("timm", "torch", "peft", "datasets", "torchvision")},
                "torch_cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                "visible_devices": str(torch.cuda.get_device_properties(0)),
                "pinned_source": pin, "data_source": data, "split_receipt": full_splits,
                "split_verified": bool(a.split_receipt), "optimizer": hp, "classes": classes}
    put_json(a.out / "manifest.json", manifest)
    rows, evaluations, checkpoints = [], [], []
    origin = time.perf_counter()
    training_seconds = 0.
    for ep in range(1, a.epochs + 1):
        model.train()
        torch.cuda.synchronize()
        start = time.perf_counter()
        loss_sum, count = 0., 0
        for x, y in tr_loader:
            x, y = x.to("cuda"), y.to("cuda")
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x).float()
                used = normalized_logits(logits, a.tau) if a.arm == "LogitNorm" else logits
                loss = F.cross_entropy(used, y, label_smoothing=.1 if a.arm == "LS_0.1" else 0.)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite training loss at epoch {ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            scheduler.step()
            loss_sum += float(loss.detach()) * len(y)
            count += len(y)
        torch.cuda.synchronize()
        training_seconds += time.perf_counter() - start
        logits, labels = collect(model, val_loader)
        stats = metrics(logits, labels)
        gamma = float(np.linalg.norm(logits - logits.mean(axis=-1, keepdims=True), axis=-1).mean())
        ref_gamma = rows[0]["centered_gamma"] if rows else gamma
        ratio = ref_gamma / gamma if gamma > 0 else 0.
        norm_z = normalized_logits(torch.from_numpy(logits), a.tau).numpy()
        ts, beta = temperature_summary(logits.astype(np.float64), labels)
        row = {"epoch": ep, "train_loss": loss_sum / count,
               **{f"val_{k}": v for k, v in stats.items()},
               "val_normalized_nll": metrics(norm_z, labels)["nll"],
               "val_scale_frozen_ep1": metrics(logits * ratio, labels)["nll"],
               "val_xfit_TS_NLL": ts, "beta_star": beta,
               "centered_gamma": gamma, "raw_gamma": float(np.linalg.norm(logits, axis=-1).mean()),
               "training_seconds": training_seconds}
        rows.append(row)
        evaluations.append(logits)
        checkpoint = a.out / f"epoch_{ep:02d}.pt"
        save_state(checkpoint, model, keys)
        checkpoints.append(checkpoint)
        print(json.dumps(row), flush=True)
    head_delta = float((checked_weight.detach() - initial_weight).abs().max())
    if not math.isfinite(head_delta) or head_delta == 0:
        raise ValueError("Classifier parameter did not train")
    np.savez_compressed(a.out / "validation.npz", logits=np.stack(evaluations), labels=labels)
    with (a.out / "runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    selected = {"raw_NLL": min(rows, key=lambda r: (r["val_nll"], r["epoch"]))["epoch"],
                "normalized_NLL": min(rows, key=lambda r: (r["val_normalized_nll"], r["epoch"]))["epoch"],
                "scale_frozen_ep1": min(rows, key=lambda r: (r["val_scale_frozen_ep1"], r["epoch"]))["epoch"],
                "xfit_TS_NLL": min(rows, key=lambda r: (r["val_xfit_TS_NLL"], r["epoch"]))["epoch"],
                "Brier": min(rows, key=lambda r: (r["val_brier"], r["epoch"]))["epoch"],
                "error_earliest": min(rows, key=lambda r: (r["val_error_pct"], r["epoch"]))["epoch"],
                "error_then_latest": min(rows, key=lambda r: (r["val_error_pct"], -r["epoch"]))["epoch"],
                "cap": a.epochs}
    results = {}
    for ep in sorted(set(selected.values())):
        path = checkpoints[ep - 1]
        load_state(path, model, keys)
        reproduced, _ = collect(model, val_loader)
        error = float(np.max(np.abs(reproduced - evaluations[ep - 1])))
        if error >= 1e-4:
            raise ValueError(f"Saved checkpoint did not reproduce logits: {error}")
        z, y = collect(model, test_loader)
        results[ep] = {"checkpoint": path.name, "reload_val_max_abs": error, **metrics(z, y)}
    summary = {"status": "completed", "checkpoint_policies": {k: results[v] | {"epoch": v, "inference_times": 1}
                                                              for k, v in selected.items()},
               "wall_seconds": time.perf_counter() - origin,
               "peak_mib": torch.cuda.max_memory_allocated() / 2**20,
               "head_parameter_max_abs_change": head_delta}
    put_json(a.out / "summary.json", summary)
