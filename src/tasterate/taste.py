"""Taste: pairwise accuracy of a predictor, rankers of known taste, and cheap predictors."""
from __future__ import annotations

import numpy as np

from . import SEED
from .bank import SPACE, configs

TOP = 37  # the top quartile of 150


def pairwise_accuracy(score: np.ndarray, truth: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Share of pairs with different truth that the score orders the same way; ties count half."""
    i, j = np.triu_indices(len(truth), 1)
    if mask is not None:
        keep = mask[i, j]
        i, j = i[keep], j[keep]
    dt, ds = np.sign(truth[i] - truth[j]), np.sign(score[i] - score[j])
    use = dt != 0
    return float(((ds[use] == dt[use]) + 0.5 * (ds[use] == 0)).mean())


def top_mask(truth: np.ndarray, both: bool) -> np.ndarray:
    """Pairs with both members in the top quartile, or pairs with at least one outside it."""
    top = np.zeros(len(truth), bool)
    top[np.argsort(-truth)[:TOP]] = True
    inside = top[:, None] & top[None, :]
    return inside if both else ~inside


def noise_for(truth: np.ndarray, p: float, rng, mask=None) -> float:
    """Noise SD (in SDs of truth) at which truth + noise has pairwise accuracy p. Bisection."""
    z = (truth - truth.mean()) / truth.std()
    e = rng.normal(size=(64, len(z)))
    lo, hi = 0.0, 200.0
    for _ in range(40):
        mid = (lo + hi) / 2
        acc = np.mean([pairwise_accuracy(z + mid * e[k], truth, mask) for k in range(e.shape[0])])
        lo, hi = (mid, hi) if acc > p else (lo, mid)
    return (lo + hi) / 2


def features(cs: list[dict]) -> np.ndarray:
    """A configuration as numbers, for the fitted predictors."""
    rows = []
    for c in cs:
        rows.append([
            c["depth"], np.log2(c["width"]), np.log10(c["lr"]), c["weight_decay"] > 0, np.log10(c["weight_decay"] + 1e-5),
            c["dropout"], np.log2(c["batch_size"]), c["activation"] == "relu", c["standardize"],
            c["optimizer"] == "sgd", c["optimizer"] == "momentum", c["optimizer"] == "adam",
        ])
    return np.array(rows, dtype=float)


def rule_of_thumb(c: dict) -> float:
    """A fixed score written before the bank existed. Higher is expected to be better."""
    target = {"adam": -2.5, "momentum": -2.0, "sgd": -1.0}[c["optimizer"]]  # log10 of a sensible learning rate
    s = -abs(np.log10(c["lr"]) - target)
    s += 0.6 if c["standardize"] else 0.0
    s += 0.3 if c["optimizer"] == "adam" else 0.0
    s += {8: -0.3, 32: 0.0, 128: 0.2}[c["width"]]
    s -= 0.3 if c["dropout"] == 0.5 else 0.0
    s -= 0.2 if c["depth"] == 4 else 0.0
    return float(s)


def cross_task(Q: np.ndarray) -> np.ndarray:
    """Predicted quality on each task from a forest fitted to the other tasks. Shape (tasks, configs)."""
    from sklearn.ensemble import RandomForestRegressor

    X = features(configs())
    out = np.empty_like(Q)
    for t in range(Q.shape[0]):
        others = [k for k in range(Q.shape[0]) if k != t]
        # Each task's quality is put on its own scale before pooling.
        Z = np.concatenate([(Q[k] - Q[k].mean()) / Q[k].std() for k in others])
        rf = RandomForestRegressor(300, min_samples_leaf=2, random_state=SEED).fit(np.tile(X, (len(others), 1)), Z)
        out[t] = rf.predict(X)
    return out


def in_task(A: np.ndarray, n: int, draws: int = 50) -> dict:
    """Pairwise accuracy on untried configurations after n experiments on the same task (one seed each)."""
    from sklearn.ensemble import RandomForestRegressor

    X = features(configs())
    Q = A.mean(axis=2)
    rng = np.random.default_rng(SEED + n)
    acc = []
    for t in range(A.shape[0]):
        for _ in range(draws):
            tried = rng.choice(A.shape[1], n, replace=False)
            rest = np.setdiff1d(np.arange(A.shape[1]), tried)
            y = A[t, tried, rng.integers(A.shape[2], size=n)]
            rf = RandomForestRegressor(100, min_samples_leaf=1, random_state=0).fit(X[tried], y)
            acc.append(pairwise_accuracy(rf.predict(X[rest]), Q[t, rest]))
    return {"n": n, "accuracy": float(np.mean(acc)), "sd_over_draws": float(np.std(acc))}
