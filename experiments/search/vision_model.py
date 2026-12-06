"""Vision LoRA training and checkpoint I/O for multi-fidelity search."""

import copy
import hashlib
import math
import random
from pathlib import Path

import numpy as np
import timm
import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from peft import LoraConfig, get_peft_model
from peft.tuners.lora.layer import Linear as PeftLinear
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T


BACKBONES = {
    "dinov3_vit_b": "vit_base_patch16_dinov3.lvd1689m",
    "siglip2_b": "vit_base_patch16_siglip_224.v2_webli",
}
CAPS = {"dtd": (1880, 1000, 1880), "dermamnist": (2000, 1003, 2005),
        "eurosat": (2000, 1000, 2000)}


def safetensors_path(blob, directory):
    path = directory / "base.safetensors"
    path.symlink_to(blob)
    return path


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def stratified(labels, count, seed):
    if len(labels) <= count:
        return np.arange(len(labels))
    rng = np.random.default_rng(seed)
    _, by_class = np.unique(labels, return_inverse=True)
    groups = [rng.permutation(np.flatnonzero(by_class == i)) for i in np.unique(by_class)]
    expected = np.array([len(group) * count / len(labels) for group in groups])
    lower = int(count >= len(groups))
    caps = np.maximum(np.floor(expected).astype(int), lower)
    while caps.sum() < count:
        room = caps < [len(group) for group in groups]
        caps[np.argmax(np.where(room, expected - caps, -np.inf))] += 1
    while caps.sum() > count:
        caps[np.argmax(np.where(caps > lower, caps - expected, -np.inf))] -= 1
    return np.sort(np.concatenate([group[:cap] for group, cap in zip(groups, caps)]))


class Images(Dataset):
    def __init__(self, split, indices, columns, transform):
        self.split, self.indices, self.columns, self.transform = split, indices, columns, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.split[int(self.indices[i])]
        img, label = (row[c] for c in self.columns)
        return self.transform(img.convert("RGB")), int(np.asarray(label).item())


class Vision:
    def __init__(self, cell, assets, out, *, pilot, batch, workers):
        self.cell, self.out, self.pilot = cell, out, pilot
        self.batch, self.workers = batch, workers
        backbone = cell["backbone"]
        self.weights = Path(assets["weights"][backbone]).absolute()
        self.weights.stat()
        self.base_model = None
        self.timm_path = (self.weights if self.weights.suffix == ".safetensors"
                          else safetensors_path(self.weights, out))
        data = assets["datasets"][cell["dataset"]]
        if "disk" in data:
            self.splits = load_from_disk(data["disk"])
        else:
            names = ("train", "validation", "val") if pilot else ("train", "validation", "val", "test")
            files = {k: v for k, v in data["parquet"].items() if k in names}
            self.splits = load_dataset("parquet", data_files=files, cache_dir=str(out.parent / "arrow"))
        if not isinstance(self.splits, DatasetDict):
            raise ValueError("Expected named dataset splits")
        if not pilot and "test" not in self.splits:
            raise ValueError("Full run requires an independent official test split")
        train = self.splits["train"]
        names = train.column_names
        self.columns = (next(c for c in ("image", "img", "jpg", "png") if c in names),
                        next(c for c in ("label", "labels", "fine_label") if c in names))
        labels = self.labels(train)
        self.nclasses = int(labels.max()) + 1
        train_cap, val_cap, _ = CAPS[cell["dataset"]]
        if pilot:
            train_cap, val_cap = 64, 32
        val_name = next((k for k in ("validation", "val") if k in self.splits), None)
        if val_name:
            val = self.splits[val_name]
            val_labels = self.labels(val)
            if pilot:
                final = stratified(val_labels, 32, 20261132)
                remaining = np.setdiff1d(np.arange(len(val)), final)
                val_idx = remaining[stratified(val_labels[remaining], val_cap, 20261130)]
                self.pilot_final = (val, final)
            else:
                val_idx = stratified(val_labels, val_cap, 20261130)
            train_idx = stratified(labels, train_cap, 20261129)
        else:
            val = train
            pool = stratified(labels, train_cap + val_cap + (32 if pilot else 0), 20261129)
            train_idx = pool[stratified(labels[pool], min(train_cap, len(pool) * 2 // 3), 20261130)]
            remaining = np.setdiff1d(pool, train_idx)
            val_idx = remaining[stratified(labels[remaining], val_cap, 20261131)]
            if pilot:
                self.pilot_final = (train, np.setdiff1d(remaining, val_idx))
        self.train, self.val = (train, train_idx), (val, val_idx)
        self.data_receipt = {k: self.split_receipt(*part)
                             for k, part in (("train", self.train), ("validation", self.val))}

    def labels(self, split):
        return np.asarray(list(split[self.columns[1]])).reshape(-1)

    @staticmethod
    def split_receipt(split, ids):
        if not len(ids):
            raise ValueError("Empty split")
        return {"count": len(ids), "fingerprint": split._fingerprint,
                "indices_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()}

    def build(self, config):
        seed_all(self.cell["training_seed"])
        if self.base_model is None:
            name = BACKBONES[self.cell["backbone"]]
            self.base_model = timm.create_model(
                name, pretrained=True, num_classes=self.nclasses, img_size=224,
                pretrained_cfg_overlay={"file": str(self.timm_path), "source": ""})
        backbone = copy.deepcopy(self.base_model)
        seed_all(self.cell["training_seed"])
        native = timm.data.resolve_model_data_config(backbone)
        normalize = T.Normalize(native["mean"], native["std"])
        bicubic = T.InterpolationMode.BICUBIC
        train_transform = T.Compose([T.RandomResizedCrop(224, scale=(0.7, 1.0), interpolation=bicubic),
                                     T.RandomHorizontalFlip(), T.ToTensor(), normalize])
        eval_transform = T.Compose([T.Resize(256, interpolation=bicubic), T.CenterCrop(224),
                                    T.ToTensor(), normalize])
        head = backbone.get_classifier()
        head_name = next(name for name, layer in backbone.named_modules() if layer is head)
        targets = [name for name, layer in backbone.named_modules()
                   if isinstance(layer, nn.Linear) and name != head_name
                   and not name.startswith(head_name + ".")]
        rank = config["lora_r"]
        lora = LoraConfig(
            r=rank, lora_alpha=2 * rank, lora_dropout=config["lora_dropout"],
            target_modules=targets, modules_to_save=[head_name])
        # Dense timm Linear layers need no optional quantized PEFT dispatchers.
        lora._register_custom_module({nn.Linear: PeftLinear})
        model = get_peft_model(backbone, lora).cuda()
        head_params, adapters = [], []
        for name, param in model.named_parameters():
            if param.requires_grad:
                (head_params if ".modules_to_save." in name else adapters).append(param)
        if not head_params or not adapters:
            raise RuntimeError("Expected trainable classifier and LoRA parameters")
        return model, adapters, head_params, train_transform, eval_transform

    def loader(self, part, transform, *, train=False):
        split, indices = part
        return DataLoader(Images(split, indices, self.columns, transform), batch_size=self.batch,
                          shuffle=train, num_workers=self.workers, pin_memory=True)

    @staticmethod
    def load(model, path):
        record = torch.load(path, weights_only=True, map_location="cpu")
        params = {k: v for k, v in model.named_parameters() if v.requires_grad}
        if set(params) != set(record["params"]):
            raise ValueError(f"Checkpoint trainable keys differ: {path}")
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(record["params"][name])
        return record

    @staticmethod
    def save(model, path, config, epoch, previous):
        state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
        if previous is not None:
            baseline = torch.load(previous, weights_only=True, map_location="cpu")["params"]
            changed = any(not torch.equal(v, baseline[k]) for k, v in state.items()
                          if ".lora_" in k)
            if not changed:
                raise RuntimeError("No LoRA tensor changed during promotion")
        torch.save({"params": state, "config": config, "epoch": epoch}, path)

    def rung(self, config, target, cap, checkpoint, prior, optimizer_path):
        model, adapters, head, train_tf, eval_tf = self.build(config)
        lr = config["lr"]
        multiplier = config["head_lr_mult"]
        opt = torch.optim.AdamW([{"params": adapters, "lr": lr}, {"params": head, "lr": lr * multiplier}],
                                weight_decay=config["weight_decay"])
        start = 0
        if prior is not None:
            start = self.load(model, prior)["epoch"]
            opt.load_state_dict(torch.load(optimizer_path, weights_only=True, map_location="cpu"))
        initial = None
        if prior is None:
            initial = {k: v.detach().cpu().clone() for k, v in model.named_parameters()
                       if v.requires_grad and ".lora_" in k}
        train_loader = self.loader(self.train, train_tf, train=True)
        for epoch in range(start + 1, target + 1):
            seed_all(self.cell["training_seed"] + epoch)
            scale = (epoch / 2 if epoch <= 2 else
                     0.5 * (1 + math.cos(math.pi * (epoch - 2) / max(1, cap - 2))))
            model.train()
            for group, base_lr in zip(opt.param_groups, (lr, lr * multiplier)):
                group["lr"] = base_lr * max(scale, 0.01)
            for x, y in train_loader:
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = F.cross_entropy(model(x.cuda(non_blocking=True)), y.cuda(non_blocking=True))
                loss.backward()
                nn.utils.clip_grad_norm_(adapters + head, 1.0, error_if_nonfinite=True)
                opt.step()
        metrics = self.score(model, self.loader(self.val, eval_tf))
        if initial is not None:
            changed = any(not torch.equal(v.detach().cpu(), initial[k])
                          for k, v in model.named_parameters() if k in initial)
            if not changed:
                raise RuntimeError("No LoRA tensor changed during initial training")
        self.save(model, checkpoint, config, target, prior)
        torch.save(opt.state_dict(), optimizer_path)
        return metrics

    def final(self, config, path):
        model, _, _, _, eval_tf = self.build(config)
        self.load(model, path)
        if self.pilot:
            part = self.pilot_final
        else:
            split = self.splits["test"]
            part = split, stratified(self.labels(split), CAPS[self.cell["dataset"]][2], 20261131)
        return self.score(model, self.loader(part, eval_tf)), self.split_receipt(*part)

    @staticmethod
    @torch.inference_mode()
    def score(model, loader):
        model.eval()
        logits, labels = [], []
        for x, y in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits.append(model(x.cuda(non_blocking=True)).float().cpu())
            labels.append(y)
        z, y = torch.cat(logits), torch.cat(labels)
        probs = z.softmax(1)
        conf, pred = probs.max(1)
        correct = pred.eq(y)
        bin_id = (conf * 15).long().clamp(max=14)
        ece = sum(abs((conf[bin_id == i] - correct[bin_id == i].float()).sum())
                  for i in range(15)) / len(y)
        return {"raw_NLL": float(F.cross_entropy(z, y)), "val_error": 1 - float(correct.float().mean()),
                "Brier": float((probs - F.one_hot(y, z.shape[1])).square().sum(1).mean()),
                "ECE": float(ece)}
