"""Join validation archives to checkpoint identifiers of search tools."""

import json
from pathlib import Path
import re

import numpy as np

from .selection import Checkpoint


def from_manifest(path):
    """Read a JSON list of checkpoints with manifest-relative prediction paths."""
    path = Path(path)
    entries = json.loads(path.read_text())
    if not isinstance(entries, list):
        raise ValueError("A checkpoint manifest must be a JSON list.")
    return tuple(Checkpoint(row["config_id"], row["budget"], row["is_final"],
                            path.parent / row["predictions"]) for row in entries)


def _join(keys, predictions, max_budget):
    keys = sorted(set(keys))
    stale = set(predictions).difference(keys)
    if stale:
        raise ValueError(f"Predictions without evaluated checkpoints: {sorted(stale)}")
    return tuple(Checkpoint(config, budget, budget == max_budget, Path(predictions[config, budget]))
                 for config, budget in keys if (config, budget) in predictions)


def from_smac(runhistory, predictions, *, max_budget, seed=None, instance=None):
    """Join SMAC 2.4.1 SUCCESS rows to files keyed by (config_id, budget).

    Select a seed and instance if several evaluations of a configuration and
    budget exist. An unspecified instance selects null only.
    """
    history = json.loads(Path(runhistory).read_text())
    keys = []
    for row in history["data"]:
        if row["status"] != 1 or row["instance"] != instance or (seed is not None and row["seed"] != seed):
            continue
        budget = row["budget"]
        keys.append((row["config_id"], max_budget if budget is None else budget))
    if len(set(keys)) != len(keys):
        raise ValueError("Ambiguous SMAC rows; select a single evaluation seed.")
    return _join(keys, predictions, max_budget)


def from_optuna(study, predictions, *, max_budget):
    """Join reported steps of completed and pruned Optuna trials."""
    keys = [(trial.number, step) for trial in study.get_trials(deepcopy=False)
            if trial.state.name in ("COMPLETE", "PRUNED")
            for step in trial.intermediate_values]
    return _join(keys, predictions, max_budget)


def from_hf_trainer(root, batches, output, *, config_id=0, final_step, device="cpu",
                    model_loader=None):
    """Collect logits from local Trainer checkpoints on reusable validation batches.

    Supply a custom loader for nonstandard classifiers or adapter checkpoints.
    Each batch is a mapping of model inputs plus a labels tensor.
    """
    import torch

    if model_loader is None:
        from transformers import AutoModelForSequenceClassification

        def model_loader(path):
            return AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)

    if iter(batches) is batches:
        raise ValueError("Validation batches must be reusable across checkpoints.")
    paths = [(int(m[1]), p) for p in Path(root).iterdir() if p.is_dir()
             and (m := re.fullmatch(r"checkpoint-(\d+)", p.name))]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for step, path in sorted(paths):
        model = model_loader(path).to(device).eval()
        logits, labels = [], []
        with torch.inference_mode():
            for batch in batches:
                labels.append(batch["labels"].detach().cpu().numpy())
                inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
                logits.append(model(**inputs).logits.float().cpu().numpy())
        if not logits:
            raise ValueError("No validation batches.")
        dest = output / f"{config_id}-{step}.npz"
        np.savez_compressed(dest, logits=np.concatenate(logits), labels=np.concatenate(labels))
        yield Checkpoint(config_id, step, step == final_step, dest)
