"""Numerical kernels for reading the original vision and language archives.

These retain the original dtype and reduction order. Public selection defaults
are separate from the recorded experiment return conventions.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

SEED = 20261129


def split_folds(labels, seed=SEED):
    out = np.empty(len(labels), dtype=np.int8)
    rng = np.random.default_rng(seed)
    offset = 0
    for label in np.unique(labels):
        idx = rng.permutation(np.flatnonzero(labels == label))
        out[idx] = (np.arange(len(idx)) + offset) % 2
        offset = (offset + len(idx)) % 2
    assert set(out) == {0, 1}
    return out


def fit_dense_beta(x, y):
    def grad(beta):
        p = np.exp(x * beta)
        return float(np.mean(np.einsum('ij,ij->i', p, x) / p.sum(axis=1) - y, dtype=np.float64))
    lo, hi = .05, 20.
    if grad(lo) >= 0:
        return lo
    if grad(hi) <= 0:
        return hi
    return brentq(grad, lo, hi, xtol=1e-5)


def centered(pairs):
    width = max(len(scores) for scores, _ in pairs)
    x = np.zeros((len(pairs), width), dtype=np.float32)
    valid = np.zeros_like(x, dtype=bool)
    y = np.empty(len(pairs), dtype=np.float32)
    for i, (scores, gold) in enumerate(pairs):
        a = np.asarray(scores, dtype=np.float64)
        a -= a.max()
        x[i, :len(a)] = a
        valid[i, :len(a)] = True
        y[i] = a[gold]
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite centered validation score")
    return x, valid, y


def fit_beta(x, valid, y):
    if not len(x):
        raise ValueError("Empty validation fitting fold")
    if valid.all():
        return fit_dense_beta(x, y)

    def gradient(beta):
        p = np.exp(x * beta) * valid
        return float(np.mean(np.einsum("ij,ij->i", p, x) / p.sum(axis=1) - y, dtype=np.float64))

    if gradient(.05) >= 0:
        return .05
    if gradient(20.) <= 0:
        return 20.
    return float(brentq(gradient, .05, 20., xtol=1e-5))


def fit_beta_nll(shifted_x: np.ndarray, target_y: np.ndarray) -> float:
    x64 = shifted_x.astype(np.float64, copy=False)
    y64 = target_y.astype(np.float64, copy=False)

    def grad(beta: float) -> float:
        p = np.exp(x64 * beta)
        return float(np.mean(np.einsum("ij,ij->i", p, x64) / p.sum(axis=1) - y64))

    lo, hi = 0.05, 20.0
    if grad(lo) >= 0.0:
        return lo
    if grad(hi) <= 0.0:
        return hi
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if grad(mid) <= 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def vision_scores(logits, labels):
    import numpy as np
    import torch
    import torch.nn.functional as F

    z, y = np.asarray(logits), np.asarray(labels)
    if (z.dtype != np.float32 or y.dtype != np.int64 or z.ndim != 2
            or y.shape != (len(z),) or len(y) < 2 or not np.isfinite(z).all()
            or y.min() < 0 or y.max() >= z.shape[1]):
        raise ValueError("Expected finite float32 logits and matching int64 class labels")
    tz, ty = torch.from_numpy(z), torch.from_numpy(y)
    prob = tz.softmax(1)
    wrong = tz.argmax(dim=1).ne(ty)
    result = {
        "raw_NLL": float(F.cross_entropy(tz, ty)),
        "val_error": 1. - float((~wrong).float().mean()),
        "val_wrong": int(wrong.sum()),
        "raw_Brier": float((prob - F.one_hot(ty, z.shape[1])).square().sum(1).mean()),
    }
    x = z.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    ix = np.arange(len(y))
    target = x[ix, y]
    folds = split_folds(y)
    nll, brier = np.empty(len(y)), np.empty(len(y))
    for fold in (0, 1):
        held = folds == fold
        beta = fit_beta_nll(x[~held], target[~held])
        e = np.exp(beta*x[held])
        den = e.sum(axis=1)
        p = e / den[:, None]
        nll[held] = np.log(den) - beta*target[held]
        brier[held] = 1. + np.einsum("ij,ij->i", p, p) - 2.*p[np.arange(held.sum()), y[held]]
    result.update(cal_NLL=float(nll.mean()), cal_Brier=float(brier.mean()))
    return result


def language_scores(options, labels):

    def brier(log_p, gold):
        prob = np.exp(log_p)
        prob[np.arange(len(gold)), gold] -= 1
        return np.einsum("ij,ij->i", prob, prob)

    labels = np.asarray(labels)
    x, valid, y = centered(list(zip(options, labels, strict=True)))
    z = np.where(valid, x.astype(np.float64), -np.inf)
    norm = logsumexp(z, axis=1)
    folds = split_folds(labels)
    nll_oof = np.empty(len(x), dtype=np.float32)
    brier_oof = np.empty(len(x), dtype=np.float64)
    for held in (0, 1):
        keep = folds == held
        beta = fit_beta(x[~keep], valid[~keep], y[~keep])
        # Keep the archived float32 OOF NLL path; score Brier at the same fitted beta.
        q = np.where(valid[keep], beta * x[keep], -np.inf)
        nll_oof[keep] = logsumexp(q, axis=1) - beta * y[keep]
        q64 = beta * z[keep]
        brier_oof[keep] = brier(q64 - logsumexp(q64, axis=1)[:, None], labels[keep])
    gold = z[np.arange(len(x)), labels]
    raw_nll = float((norm - gold).mean())
    beta_star = float(fit_beta(x, valid, y))
    profiled_nll = min(raw_nll, float((logsumexp(beta_star * z, axis=1) - beta_star * gold).mean()))
    return dict(raw_nll=raw_nll, beta_star=beta_star, profiled_nll=profiled_nll,
                scale_gap=raw_nll - profiled_nll,
                chance_val_err_pp=100 * float(np.mean(1 - 1 / valid.sum(axis=1))),
                val_err_pp=100 * float(np.mean(z.argmax(axis=1) != labels)),
                raw_brier=float(brier(z - norm[:, None], labels).mean()),
                cal_nll=float(nll_oof.mean(dtype=np.float64)), cal_brier=float(brier_oof.mean()))
