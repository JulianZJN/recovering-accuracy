"""Checkpoint selection does not use evaluation or test performance."""

from dataclasses import dataclass, fields
import math
from pathlib import Path

import numpy as np

from .scores import FOLD_SEED, Scores, score_predictions

RULES = tuple(field.name for field in fields(Scores))
SCOPES = ("all_evaluated", "final_rung")


@dataclass(frozen=True)
class Checkpoint:
    config_id: int
    budget: float
    is_final: bool
    predictions: Path


@dataclass(frozen=True)
class ScoredCheckpoint:
    checkpoint: Checkpoint
    scores: Scores


@dataclass(frozen=True)
class Reselection:
    winner: Checkpoint
    rows: tuple[ScoredCheckpoint, ...]


def choose(rows, *, rule="cal_brier", scope="all_evaluated"):
    """Rank precomputed scores using the public return convention."""
    if rule not in RULES or scope not in SCOPES:
        raise ValueError(f"Use a rule from {RULES} and a scope from {SCOPES}.")
    eligible = [row for row in rows if scope == "all_evaluated" or row.checkpoint.is_final]
    if not eligible:
        raise ValueError(f"No eligible checkpoints in {scope}.")

    def key(row):
        step = row.checkpoint.budget
        return getattr(row.scores, rule), -step if rule == "val_error" else step, row.checkpoint.config_id

    return min(eligible, key=key).checkpoint


def select(checkpoints, *, rule="cal_brier", scope="all_evaluated", seed=FOLD_SEED):
    """Read NPZ validation predictions; return the winner and the full score table."""
    rows = []
    seen = set()
    reference = None
    highest = None
    for cp in checkpoints:
        identity = cp.config_id, cp.budget
        if (type(cp.config_id) is not int or cp.config_id < 0 or not math.isfinite(cp.budget)
                or cp.budget < 0 or type(cp.is_final) is not bool or identity in seen):
            raise ValueError(f"Invalid or duplicate checkpoint metadata: {cp}.")
        seen.add(identity)
        highest = cp.budget if highest is None else max(highest, cp.budget)
        with np.load(cp.predictions, allow_pickle=False) as pack:
            logits, labels = pack["logits"], pack["labels"]
            if reference is None:
                reference = labels
            elif not np.array_equal(labels, reference):
                raise ValueError("All checkpoints must share validation labels and ordering.")
            rows.append(ScoredCheckpoint(cp, score_predictions(logits, labels, seed=seed)))
    if any(row.checkpoint.is_final and row.checkpoint.budget != highest for row in rows):
        raise ValueError("Final-rung checkpoints must share the highest budget.")
    return Reselection(choose(rows, rule=rule, scope=scope), tuple(rows))
