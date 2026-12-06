"""Fine-tune one classifier in the fixed vision candidate pool."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from datasets import load_dataset
import timm
from peft import LoraConfig, get_peft_model


BACKBONES = {
    "dinov3_vit_b": "vit_base_patch16_dinov3.lvd1689m",
    "dinov3_convnext_b": "convnext_base.dinov3_lvd1689m",
    "siglip2_b": "vit_base_patch16_siglip_224.v2_webli",
    "pe_core_b": "vit_pe_core_base_patch16_224.fb",
    "radio_v3_b": "vit_base_patch16_radio_v3.c_radio",
    "aimv2_l": "aimv2_large_patch14_224.apple_pt",
}
RESIZE_GRID = {BACKBONES["dinov3_vit_b"], BACKBONES["radio_v3_b"]}

RECIPES = {
    "R1_lora8_5e4":  {"kind": "lora", "r": 8,  "alpha": 16, "lr": 5e-4, "head_mult": 1.0,  "wd": 1e-2},
    "R2_lora16_2e4": {"kind": "lora", "r": 16, "alpha": 32, "lr": 2e-4, "head_mult": 1.0,  "wd": 1e-2},
    "R3_ft_3e5":     {"kind": "ft",   "r": 0,  "alpha": 0,  "lr": 3e-5, "head_mult": 10.0, "wd": 5e-2},
    "R4_ft_1e4":     {"kind": "ft",   "r": 0,  "alpha": 0,  "lr": 1e-4, "head_mult": 10.0, "wd": 5e-2},
}

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stratified_subsample(labels: np.ndarray, max_n: int, seed: int = 20261129) -> np.ndarray:
    n = len(labels)
    if n <= max_n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(labels, return_counts=True)
    # Proportional allocation with at least 1 per class
    alloc = np.maximum(1, np.floor(counts / n * max_n).astype(int))
    diff = max_n - int(alloc.sum())
    if diff > 0:
        order = np.argsort(-(counts - alloc))
        for i in range(diff):
            alloc[order[i % len(order)]] += 1
    elif diff < 0:
        order = np.argsort(-alloc)
        for i in range(-diff):
            if alloc[order[i % len(order)]] > 1:
                alloc[order[i % len(order)]] -= 1
    idx = []
    for c, k in zip(classes, alloc):
        c_idx = np.where(labels == c)[0]
        chosen = rng.choice(c_idx, size=min(int(k), len(c_idx)), replace=False)
        idx.append(chosen)
    return np.sort(np.concatenate(idx))


class TransformedDataset(Dataset):
    def __init__(self, hf_split, indices, transform, img_col: str, lbl_col: str):
        self.ds = hf_split
        self.indices = indices
        self.transform = transform
        self.img_col = img_col
        self.lbl_col = lbl_col

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.ds[int(self.indices[i])]
        img = row[self.img_col]
        if not hasattr(img, "mode"):
            from PIL import Image
            img = Image.fromarray(np.asarray(img))
        if img.mode != "RGB":
            img = img.convert("RGB")
        y = row[self.lbl_col]
        if isinstance(y, (np.ndarray, list, tuple)):
            y = int(np.asarray(y).reshape(-1)[0])
        return self.transform(img), int(y)


HF_DATASET_SPECS = {
    "dtd":        {"repo": "tanganke/dtd",                  "train_cap": 1880, "val_cap": 1000, "test_cap": 1880},
    "dermamnist": {"repo": "danjacobellis/dermamnist_224",  "train_cap": 2000, "val_cap": 1003, "test_cap": 2005},
    "eurosat":    {"repo": "tanganke/eurosat",              "train_cap": 2000, "val_cap": 1000, "test_cap": 2000},
    "resisc45":   {"repo": "timm/resisc45",                 "train_cap": 2000, "val_cap": 1000, "test_cap": 2000},
    "pets":       {"repo": "timm/oxford-iiit-pet",          "train_cap": 2000, "val_cap": 1000, "test_cap": 2000},
    "cars":       {"repo": "tanganke/stanford_cars",        "train_cap": 2000, "val_cap": 1000, "test_cap": 2000},
    "gtsrb":      {"repo": "tanganke/gtsrb",                "train_cap": 2000, "val_cap": 1000, "test_cap": 2000},
    "cifar100":   {"repo": "tanganke/cifar100",             "train_cap": 2000, "val_cap": 1000, "test_cap": 2000},
    "stl10":      {"repo": "tanganke/stl10",                "train_cap": 2000, "val_cap": 1000, "test_cap": 2000},
    "sun397":     {"repo": "tanganke/sun397",               "train_cap": 2000, "val_cap": 1000, "test_cap": 2000},
}


def stratified_split_two(labels: np.ndarray, n_a: int, n_b: int, seed: int = 20261129):
    """Deterministically partition labels into disjoint stratified train (<=n_a) and val (<=n_b)."""
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    if total <= n_a + n_b:
        frac_a = n_a / float(n_a + n_b)
        idx_a, idx_b = [], []
        for c in classes:
            c_idx = rng.permutation(np.where(labels == c)[0])
            ka = max(1, min(len(c_idx) - 1, int(round(len(c_idx) * frac_a)))) if len(c_idx) >= 2 else len(c_idx)
            idx_a.append(c_idx[:ka])
            if ka < len(c_idx):
                idx_b.append(c_idx[ka:])
        return np.sort(np.concatenate(idx_a)), np.sort(np.concatenate(idx_b))
    # Enough data: draw n_a + n_b stratified, then split
    pool = stratified_subsample(labels, n_a + n_b, seed=seed)
    pool_labels = labels[pool]
    sub_a_rel = stratified_subsample(pool_labels, n_a, seed=seed + 1)
    mask = np.zeros(len(pool), dtype=bool)
    mask[sub_a_rel] = True
    return np.sort(pool[mask]), np.sort(pool[~mask])


def load_raw_dataset(name: str, dataset_cache, *, datasets=None):
    """Return (train_ds, train_idx, val_ds, val_idx, test_ds, test_idx, num_classes, img_col, lbl_col)."""
    if name not in HF_DATASET_SPECS:
        raise ValueError(f"Unsupported dataset: {name}")
    spec = HF_DATASET_SPECS[name]
    ds_dict = load_dataset(spec["repo"], cache_dir=dataset_cache) if datasets is None else datasets
    splits = list(ds_dict.keys())
    tr_split = ds_dict["train"]
    cols = tr_split.column_names
    img_col = next(c for c in ("image", "img", "jpg", "png") if c in cols)
    lbl_col = next(c for c in ("label", "labels", "fine_label") if c in cols)

    tr_y_all = np.asarray(tr_split[lbl_col]).reshape(-1)
    num_classes = int(tr_y_all.max()) + 1

    if "validation" in splits or "val" in splits:
        va_split = ds_dict["validation" if "validation" in splits else "val"]
        va_y = np.asarray(va_split[lbl_col]).reshape(-1)
        tr_idx = stratified_subsample(tr_y_all, spec["train_cap"], seed=20261129)
        va_idx = stratified_subsample(va_y, spec["val_cap"], seed=20261130)
    else:
        va_split = tr_split
        tr_idx, va_idx = stratified_split_two(tr_y_all, spec["train_cap"], spec["val_cap"], seed=20261129)

    te_split = ds_dict["test"] if "test" in splits else va_split
    te_y = np.asarray(te_split[lbl_col]).reshape(-1)
    te_idx = stratified_subsample(te_y, spec["test_cap"], seed=20261131)
    return tr_split, tr_idx, va_split, va_idx, te_split, te_idx, num_classes, img_col, lbl_col


def build_transforms(model):
    cfg = timm.data.resolve_model_data_config(model)
    mean = cfg["mean"]
    std = cfg["std"]
    interp = T.InterpolationMode.BICUBIC
    tr_tf = T.Compose([
        T.RandomResizedCrop(224, scale=(0.7, 1.0), interpolation=interp),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
    ev_tf = T.Compose([
        T.Resize(256, interpolation=interp),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std),
    ])
    return tr_tf, ev_tf, cfg


def create_model_and_optimizer(backbone_key: str, recipe_key: str, num_classes: int, weights: Path):
    model_id = BACKBONES[backbone_key]
    kwargs = {"pretrained": True, "num_classes": num_classes}
    if model_id in RESIZE_GRID:
        kwargs["img_size"] = 224
    kwargs["pretrained_cfg_overlay"] = {"file": str(weights), "source": ""}
    model = timm.create_model(model_id, **kwargs)
    tr_tf, ev_tf, data_cfg = build_transforms(model)

    # Identify classifier head parameter names robustly across timm architectures
    clf = model.get_classifier()
    head_ids = {id(p) for p in clf.parameters()} if isinstance(clf, nn.Module) else set()
    head_param_names = [n for n, p in model.named_parameters() if id(p) in head_ids]
    if not head_param_names:
        head_param_names = [n for n, _ in model.named_parameters() if n.startswith(("head.", "fc.", "classifier."))]
    head_prefixes = tuple({n.split(".")[0] for n in head_param_names})

    rec = RECIPES[recipe_key]
    if rec["kind"] == "lora":
        # Collect all Linear leaf names in trunk (excluding classifier head)
        trunk_linear_leaves = set()
        for mod_name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and not mod_name.startswith(head_prefixes):
                trunk_linear_leaves.add(mod_name.split(".")[-1])
        target_modules = sorted(trunk_linear_leaves)
        if not target_modules:
            raise RuntimeError(f"No trunk Linear modules found for LoRA in {backbone_key}")
        lcfg = LoraConfig(
            r=rec["r"],
            lora_alpha=rec["alpha"],
            lora_dropout=0.05,
            target_modules=target_modules,
            modules_to_save=list(head_prefixes),
            bias="none",
        )
        model = get_peft_model(model, lcfg)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=rec["lr"], weight_decay=rec["wd"])
    else:
        head_params, trunk_params = [], []
        for n, p in model.named_parameters():
            p.requires_grad = True
            if n.startswith(head_prefixes):
                head_params.append(p)
            else:
                trunk_params.append(p)
        opt = torch.optim.AdamW(
            [
                {"params": trunk_params, "lr": rec["lr"]},
                {"params": head_params, "lr": rec["lr"] * rec["head_mult"]},
            ],
            weight_decay=rec["wd"],
        )

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, opt, tr_tf, ev_tf, data_cfg, total_p, train_p, head_prefixes


@torch.no_grad()
def evaluate_logits(model, loader, device):
    model.eval()
    logits_all, labels_all = [], []
    loss_sum, n_total = 0.0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.float(), y, reduction="sum")
        loss_sum += float(loss.item())
        n_total += int(y.shape[0])
        logits_all.append(logits.float().cpu().numpy())
        labels_all.append(y.cpu().numpy())
    logits_cat = np.concatenate(logits_all, axis=0)
    labels_cat = np.concatenate(labels_all, axis=0)
    preds = logits_cat.argmax(axis=1)
    err = float(np.mean(preds != labels_cat) * 100.0)
    return loss_sum / max(n_total, 1), err, logits_cat.astype(np.float16), labels_cat.astype(np.int32)


def run_single(dataset_name: str, backbone_key: str, recipe_key: str, seed: int, epochs: int, gpu_id: int, out_dir: Path, raw_ds_cache: dict, weights: Path, *, label_smoothing=0.0):
    run_id = f"{dataset_name}__{backbone_key}__{recipe_key}__s{seed}"
    done_marker = out_dir / f"{run_id}.done.json"
    if done_marker.exists():
        previous = json.loads(done_marker.read_text())
        if previous.get("label_smoothing", 0.0) != label_smoothing or previous["epochs"] != epochs:
            raise ValueError("Existing output uses a different training condition.")
        print(f"[GPU {gpu_id}] SKIP (done): {run_id}", flush=True)
        return previous

    device = torch.device(f"cuda:{gpu_id}")
    set_seed(seed)
    tr_raw, tr_idx, va_raw, va_idx, te_raw, te_idx, num_classes, img_col, lbl_col = raw_ds_cache[dataset_name]
    model, opt, tr_tf, ev_tf, data_cfg, total_p, train_p, _ = create_model_and_optimizer(backbone_key, recipe_key, num_classes, weights)
    model.to(device)

    tr_loader = DataLoader(TransformedDataset(tr_raw, tr_idx, tr_tf, img_col, lbl_col), batch_size=32, shuffle=True, num_workers=4, pin_memory=True, drop_last=False)
    va_loader = DataLoader(TransformedDataset(va_raw, va_idx, ev_tf, img_col, lbl_col), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)
    te_loader = DataLoader(TransformedDataset(te_raw, te_idx, ev_tf, img_col, lbl_col), batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    total_steps = max(1, epochs * len(tr_loader))
    warmup_steps = max(1, len(tr_loader))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    torch.cuda.reset_peak_memory_stats(device)

    curves = []
    val_logits_epochs, test_logits_epochs = [], []
    val_labels, test_labels = None, None
    cum_sec = 0.0
    nan_flag = False

    for ep in range(1, epochs + 1):
        torch.cuda.synchronize(device)
        t_ep = time.perf_counter()
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for x, y in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.float(), y, label_smoothing=label_smoothing)
            if not torch.isfinite(loss):
                nan_flag = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_loss_sum += float(loss.item()) * int(y.shape[0])
            tr_n += int(y.shape[0])
        torch.cuda.synchronize(device)
        ep_sec = time.perf_counter() - t_ep
        cum_sec += ep_sec

        if nan_flag:
            raise RuntimeError(f"NaN loss in {run_id} at epoch {ep}")

        va_loss, va_err, va_log, va_lab = evaluate_logits(model, va_loader, device)
        te_loss, te_err, te_log, te_lab = evaluate_logits(model, te_loader, device)
        val_logits_epochs.append(va_log)
        test_logits_epochs.append(te_log)
        val_labels, test_labels = va_lab, te_lab

        curves.append({
            "epoch": ep,
            "train_loss": tr_loss_sum / max(tr_n, 1),
            "val_loss": va_loss,
            "val_err": va_err,
            "test_loss": te_loss,
            "test_err": te_err,
            "epoch_sec": ep_sec,
            "cum_sec": cum_sec,
        })

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    # Save compact compressed fp16 logits (val & test) + atomic done summary
    out_dir.mkdir(parents=True, exist_ok=True)
    logits_path = out_dir / f"{run_id}.logits.npz"
    tmp_logits = out_dir / f".{run_id}.logits.tmp.npz"
    np.savez_compressed(
        tmp_logits,
        val_logits=np.stack(val_logits_epochs, axis=0),   # [E, N_val, C] fp16
        test_logits=np.stack(test_logits_epochs, axis=0), # [E, N_test, C] fp16
        val_labels=val_labels,
        test_labels=test_labels,
    )
    tmp_logits.replace(logits_path)

    best_ep = int(np.argmin([c["val_err"] for c in curves]))
    summary = {
        "run_id": run_id,
        "dataset": dataset_name,
        "backbone": backbone_key,
        "model_id": BACKBONES[backbone_key],
        "recipe": recipe_key,
        "seed": seed,
        "epochs": epochs,
        "label_smoothing": label_smoothing,
        "total_params": total_p,
        "trainable_params": train_p,
        "peak_vram_mb": round(peak_mb, 1),
        "mean_epoch_sec": round(cum_sec / epochs, 3),
        "total_train_sec": round(cum_sec, 2),
        "final_val_err": round(curves[-1]["val_err"], 3),
        "final_test_err": round(curves[-1]["test_err"], 3),
        "best_val_epoch": best_ep + 1,
        "best_val_err": round(curves[best_ep]["val_err"], 3),
        "test_at_best_val": round(curves[best_ep]["test_err"], 3),
        "logits_kb": round(logits_path.stat().st_size / 1024.0, 1),
        "curves": curves,
    }
    tmp_done = out_dir / f".{run_id}.done.tmp"
    tmp_done.write_text(json.dumps(summary, indent=2))
    tmp_done.replace(done_marker)
    print(
        f"[GPU {gpu_id}] DONE {run_id:38s} | ep_s={summary['mean_epoch_sec']:5.2f} vram={summary['peak_vram_mb']:6.0f}MB "
        f"| best@{summary['best_val_epoch']:2d} val={summary['best_val_err']:5.2f}% test={summary['test_at_best_val']:5.2f}% "
        f"| final test={summary['final_test_err']:5.2f}% | logits={summary['logits_kb']:6.1f}KB",
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=HF_DATASET_SPECS, required=True)
    parser.add_argument("--backbone", choices=BACKBONES, required=True)
    parser.add_argument("--recipe", choices=RECIPES, required=True)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--label-smoothing", type=float, choices=(0.0, 0.1), default=0.0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--weight-file", type=Path, required=True)
    parser.add_argument("--dataset-cache")
    parser.add_argument("--dataset-dir", type=Path, help="Pinned DatasetDict saved to disk")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if not args.weight_file.is_file() or args.weight_file.suffix != ".safetensors":
        parser.error("provide the pinned local safetensors for this backbone")
    dataset = None
    if args.dataset_dir is not None:
        from datasets import load_from_disk
        dataset = load_from_disk(str(args.dataset_dir))
    cache = {args.task: load_raw_dataset(args.task, args.dataset_cache, datasets=dataset)}
    run_single(args.task, args.backbone, args.recipe, args.seed, args.epochs,
               args.gpu, args.output, cache, args.weight_file.resolve(), label_smoothing=args.label_smoothing)


if __name__ == "__main__":
    main()
