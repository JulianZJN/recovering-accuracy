"""Find complete fixed pools in outputs made by the per-candidate trainers."""

from collections import defaultdict
from dataclasses import dataclass
import gzip
from itertools import product
import json
from pathlib import Path

import numpy as np

V_TASKS = ("cars", "cifar100", "dermamnist", "dtd", "eurosat", "gtsrb", "pets", "resisc45", "stl10", "sun397")
V_MODELS = ("aimv2_l", "dinov3_convnext_b", "dinov3_vit_b", "pe_core_b", "radio_v3_b", "siglip2_b")
V_CONFIGS = ("R1_lora8_5e4", "R2_lora16_2e4", "R3_ft_3e5", "R4_ft_1e4")
L_TASKS = ("arc_challenge", "boolq", "financial_phrasebank", "medqa", "openbookqa", "sciq")
L_MODELS = ("HuggingFaceTB/SmolLM3-3B", "allenai/OLMo-2-1124-7B", "Qwen/Qwen3-4B", "microsoft/Phi-4-mini-instruct")
L_CONFIGS = tuple(product((5e-5, 2e-4), (8, 32)))
V_STEPS = tuple(range(1, 21))
L_STEPS = tuple(range(32, 513, 32))
ROLES = ("val", "test")


def vision_artifacts(root, task, seed, suffix="done.json"):
    """List runs in a directory containing only the designated fixed-pool grid."""
    paths = sorted(root.rglob(f"{task}__*__s{seed}.{suffix}"))
    if len({path.name for path in paths}) != len(paths):
        raise ValueError(f"Duplicate candidate artifacts for {task}/seed {seed}; provide only the fixed pool")
    return paths


@dataclass
class Panel:
    domain: str
    task: str
    seed: int
    candidates: list
    steps: tuple
    classes: int
    labels: dict
    support: dict

    @property
    def key(self):
        return self.domain, self.task, self.seed


def _rows(path):
    reader = gzip.open if path.suffix == ".gz" else Path.open
    with reader(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def _panels(root, domain, splits=None):
    by_panel = defaultdict(dict)
    vision = domain == "vision"
    if vision:
        for path in sorted(root.rglob("*.done.json")):
            m = json.loads(path.read_text())
            if tuple(row["epoch"] for row in m["curves"]) != V_STEPS:
                raise ValueError(f"Expected every trained vision epoch: {path}")
            key = m["dataset"], m["seed"]
            identity = m["backbone"], m["recipe"]
            archive = path.with_name(path.name.removesuffix(".done.json")+".logits.npz")
            if identity in by_panel[key]:
                raise ValueError(f"Duplicate vision pool candidate: {path}")
            by_panel[key][identity] = archive
        tasks, expected, steps = V_TASKS, set(product(V_MODELS, V_CONFIGS)), V_STEPS
    else:
        for path in sorted(root.rglob("milestones.jsonl")):
            rows = list(_rows(path))
            if tuple(r["step"] for r in rows) != (0, *L_STEPS):
                raise ValueError(f"Expected every trained language milestone: {path}")
            m = rows[-1]
            key = m["task"], m["seed"]
            identity = m["model"], (m["lr"], m["rank"])
            if identity in by_panel[key]:
                raise ValueError(f"Duplicate language pool candidate: {path}")
            by_panel[key][identity] = path.parent/"predictions.jsonl"
        tasks, expected, steps = L_TASKS, set(product(L_MODELS, L_CONFIGS)), L_STEPS
    if set(by_panel) != set(product(tasks, range(3))):
        raise ValueError(f"The {domain} pool does not match the task and seed grid.")
    for (task, seed), members in sorted(by_panel.items()):
        if set(members) != expected:
            raise ValueError(f"Incomplete candidate panel: {domain}/{task}/{seed}")
        candidates = [members[k] for k in sorted(members)]
        if vision:
            with np.load(candidates[0], allow_pickle=False) as pack:
                labels = {r: pack[r+"_labels"] for r in ROLES}
                k = pack["val_logits"].shape[-1]
            support = {}
        else:
            label_rows = {role: list(_rows(splits/task/(role+".jsonl"))) for role in ROLES}
            labels = {role: np.asarray([r["answer"] for r in records]) for role, records in label_rows.items()}
            support = {role: {r["id"]: (i, len(r["choices"])) for i, r in enumerate(records)}
                       for role, records in label_rows.items()}
            if set(support["val"]) & set(support["test"]):
                raise ValueError(f"Validation and test identities overlap: {task}")
            k = max(width for values in support.values() for _, width in values.values())
        yield Panel(domain, task, seed, candidates, steps, k, labels, support)


def vision_panels(root):
    return list(_panels(root, "vision"))


def language_panels(root, splits):
    return list(_panels(root, "language", splits))


def load_candidate(panel, path):
    if panel.domain == "vision":
        with np.load(path, allow_pickle=False) as pack:
            arrays = {}
            for role, labels in panel.labels.items():
                z = pack[role+"_logits"]
                if (z.shape != (len(panel.steps), len(labels), panel.classes)
                        or not np.array_equal(labels, pack[role+"_labels"]) or not np.isfinite(z).all()):
                    raise ValueError(f"Unexpected vision labels or logits: {path}, {role}")
                arrays[role] = z
        return arrays
    shapes = {r: (len(panel.steps), len(y)) for r, y in panel.labels.items()}
    logits = {r: np.full((*shape, panel.classes), -np.inf) for r, shape in shapes.items()}
    seen = {r: np.zeros(shape, dtype=bool) for r, shape in shapes.items()}
    step_index = {step: i for i, step in enumerate(panel.steps)}
    for row in _rows(path):
        if row["step"] == 0:
            continue
        role = row["split"]
        i, width = panel.support[role][row["id"]]
        t = step_index[row["step"]]
        scores = row["option_logprobs"]
        if (seen[role][t,i] or row["gold"] != panel.labels[role][i]
                or len(scores) != width or not np.isfinite(scores).all()):
            raise ValueError(f"Unexpected language row: {path}, {role}, {row['id']}")
        seen[role][t,i] = True
        logits[role][t,i,:width] = scores
    if not all(x.all() for x in seen.values()):
        raise ValueError(f"Incomplete checkpoint predictions: {path}")
    return logits
