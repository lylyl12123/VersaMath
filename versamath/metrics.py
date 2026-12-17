"""All reported rates are fractions. Entropies use natural logarithms."""

from math import comb

import numpy as np


def pass_at_k(total, correct, k):
    if not 0 <= correct <= total or not 1 <= k <= total:
        raise ValueError("Expected 0 <= correct <= total and 1 <= k <= total.")
    return 1.0 - comb(total - correct, k) / comb(total, k)


def similarities(a, b):
    """Cosines between the rows of two already normalized matrices."""
    return np.clip(a @ b.T, -1.0, 1.0).astype(np.float64)


def step_similarity(a, b):
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    return float(similarities(short, long).max(axis=1).mean())


def assignments(scores, tau):
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 2 or not x.shape[0] or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite similarities and at least two reference strategies.")
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive.")
    weights = np.exp((x - x.max(axis=1, keepdims=True)) / tau)
    return weights / weights.sum(axis=1, keepdims=True)


def entropy(p):
    return -(p * np.log(np.maximum(p, 1e-300))).sum(axis=-1)


def strategy_metrics(probabilities):
    """One row per correct response, one column per reference strategy."""
    p = np.asarray(probabilities, dtype=np.float64)
    m = p.shape[1]
    mean_entropy = entropy(p).mean()
    coverage = float(np.exp(entropy(p.mean(axis=0))))
    dispersion = float(np.exp(mean_entropy))
    extra = max(0.0, coverage - dispersion) if len(p) > 1 else 0.0
    return {"C": coverage, "D": dispersion, "extra": extra, "EG": extra / (m - 1),
            "coverage_ratio": coverage / m, "dispersion": float(mean_entropy / np.log(m))}
