"""Scores defined on a common, ordered validation set."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

FOLD_SEED = 20261129
BETA_MIN, BETA_MAX = 0.05, 20.0


@dataclass(frozen=True)
class Scores:
    raw_nll: float
    raw_brier: float
    val_error: float
    cal_nll: float
    cal_brier: float


def _prepare(logits, labels):
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels)
    if (z.ndim != 2 or z.shape[1] < 2 or len(z) == 0
            or y.shape != (len(z),) or y.dtype.kind not in "iu"):
        raise ValueError("Expected nonempty N x K logits and N integer class labels.")
    finite = np.isfinite(z)
    if (np.isnan(z).any() or np.isposinf(z).any() or np.any(finite.sum(axis=1) < 2)
            or np.any(y < 0) or np.any(y >= z.shape[1])
            or not np.all(finite[np.arange(len(y)), y])):
        raise ValueError("Each row needs two valid options, including the label; only -inf masks options.")
    return z - z.max(axis=1, keepdims=True), y


def stratified_halves(labels, seed=FOLD_SEED):
    """Alternate seeded permutations within classes, carrying parity across classes."""
    y = np.asarray(labels)
    if y.ndim != 1 or len(y) < 2:
        raise ValueError("Cross-fitting needs at least two validation examples.")
    halves = np.empty(len(y), dtype=np.int8)
    rng = np.random.default_rng(seed)
    offset = 0
    for label in np.unique(y):
        indices = rng.permutation(np.flatnonzero(y == label))
        halves[indices] = (np.arange(len(indices)) + offset) % 2
        offset = (offset + len(indices)) % 2
    return halves


def _fit(z, y):
    safe = np.where(np.isfinite(z), z, 0.0)
    truth = z[np.arange(len(y)), y]

    def gradient(beta):
        weight = np.exp(beta * z)
        return np.mean(np.einsum("ij,ij->i", weight, safe) / weight.sum(axis=1) - truth)

    if gradient(BETA_MIN) >= 0:
        return BETA_MIN
    if gradient(BETA_MAX) <= 0:
        return BETA_MAX
    return brentq(gradient, BETA_MIN, BETA_MAX, xtol=1e-11)


def fit_inverse_temperature(logits, labels):
    """Minimize validation NLL over the closed interval [0.05, 20]."""
    return _fit(*_prepare(logits, labels))


def _losses(z, y, beta):
    logp = beta * z - logsumexp(beta * z, axis=1, keepdims=True)
    rows = np.arange(len(y))
    nll = -logp[rows, y].mean()
    p = np.exp(logp)
    p[rows, y] -= 1
    brier = np.einsum("ij,ij->i", p, p).mean()
    return float(nll), float(brier)


def score_predictions(logits, labels, *, seed=FOLD_SEED):
    """Average the two directions of stratified temperature cross-fitting."""
    z, y = _prepare(logits, labels)
    halves = stratified_halves(y, seed)
    raw_nll, raw_brier = _losses(z, y, 1.0)
    held_out = []
    for fold in (0, 1):
        held = halves == fold
        beta = _fit(z[~held], y[~held])
        held_out.append(_losses(z[held], y[held], beta))
    cal_nll, cal_brier = np.mean(held_out, axis=0).tolist()
    return Scores(raw_nll, raw_brier, float(np.mean(z.argmax(axis=1) != y)), cal_nll, cal_brier)
