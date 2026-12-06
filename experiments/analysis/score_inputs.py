"""Read ordered validation and held-out score arrays from an archive."""

from collections import defaultdict
import json
from statistics import fmean

import numpy as np
from scipy.special import logsumexp

TASKS = ("arc_challenge", "boolq", "financial_phrasebank", "medqa", "openbookqa", "sciq")


def split_ids(root):
    return {t:{role:[json.loads(line)["id"] for line in (root/t/(role+".jsonl")).read_text().splitlines()]
               for role in ("val","test")} for t in TASKS}


def heldout_for_actions(path, selected_steps, ids, betas):
    order = set(ids)
    options = {s:{} for s in selected_steps}
    labels = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != "test":
                raise ValueError("Expected a held-out row.")
            step, key = row["step"], row["id"]
            if step not in options:
                continue
            if key not in order or key in options[step] or labels.setdefault(key,row["gold"]) != row["gold"]:
                raise ValueError("Held-out support or label order changed.")
            options[step][key] = (row["option_logprobs"], row["gold"])
    if any(set(rows) != order for rows in options.values()):
        raise ValueError("Missing selected held-out rows.")
    metrics = {s: calibrated_option_metrics(tuple(rows.values()), betas[s]) for s,rows in options.items()}
    return {s:m["test_error_pp"] for s,m in metrics.items()}, metrics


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


def calibrated_option_metrics(options, beta):
    scores, y = zip(*options, strict=True)
    z = np.full((len(scores), max(map(len, scores))), -np.inf, dtype=np.float64)
    for i, row in enumerate(scores):
        z[i, :len(row)] = row
    return calibrated_metrics(z, y, beta)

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
