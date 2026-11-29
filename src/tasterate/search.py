"""The search: how many experiments a ranker saves over choosing at random."""
from __future__ import annotations

import numpy as np

from . import SEED
from .taste import TOP, noise_for, pairwise_accuracy, top_mask

TARGET = 0.01  # regret of one accuracy point
DRAWS = 2000


def regret_curve(orders: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Expected regret after running the first b configurations of each order, b = 1..n."""
    best = np.maximum.accumulate(truth[orders], axis=1)
    return truth.max() - best.mean(axis=0)


def needed(curve: np.ndarray) -> int:
    """Smallest budget at which expected regret is at most the target."""
    ok = np.flatnonzero(curve <= TARGET + 1e-12)
    return int(ok[0]) + 1


def random_orders(n: int, rng, draws=DRAWS) -> np.ndarray:
    return np.argsort(rng.random((draws, n)), axis=1)


def noisy_orders(truth: np.ndarray, sigma: float, rng, draws=DRAWS, shuffle_top=False) -> np.ndarray:
    z = (truth - truth.mean()) / truth.std()
    s = z[None, :] + sigma * rng.normal(size=(draws, len(z)))
    if shuffle_top:  # no taste within the top quartile: its members' scores are exchanged at random
        top = np.argsort(-truth)[:TOP]
        for k in range(draws):
            s[k, top] = s[k, rng.permutation(top)]
    return np.argsort(-s, axis=1)


def fixed_orders(score: np.ndarray, rng, draws=200) -> np.ndarray:
    """Orders from a fixed score, ties broken at random."""
    return np.argsort(-(score[None, :] + 1e-9 * rng.random((draws, len(score)))), axis=1)


def exchange_rate(Q: np.ndarray, ps=(0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)) -> dict:
    """Experiments needed and speedup for rankers of known pairwise accuracy, per task and pooled."""
    rng = np.random.default_rng(SEED)
    out = {"p": list(ps), "tasks": []}
    for t in range(Q.shape[0]):
        q = Q[t]
        base = needed(regret_curve(random_orders(len(q), rng), q))
        row = {"random": base, "needed": [], "speedup": [], "good_configs": int((q >= q.max() - TARGET).sum())}
        for p in ps:
            if p == 0.5:
                b = base
            else:
                b = needed(regret_curve(noisy_orders(q, noise_for(q, p, rng), rng), q))
            row["needed"].append(b)
            row["speedup"].append(base / b)
        out["tasks"].append(row)
    S = np.array([r["speedup"] for r in out["tasks"]])
    out["speedup_geomean"] = [float(x) for x in np.exp(np.log(S).mean(axis=0))]
    out["speedup_min"] = [float(x) for x in S.min(axis=0)]
    out["speedup_max"] = [float(x) for x in S.max(axis=0)]
    return out


def avoid_bad(Q: np.ndarray, p: float = 0.8) -> dict:
    """A ranker with taste p everywhere, against one with taste p except within the top quartile."""
    rng = np.random.default_rng(SEED + 1)
    full, partial, check = [], [], []
    for t in range(Q.shape[0]):
        q = Q[t]
        base = needed(regret_curve(random_orders(len(q), rng), q))
        full.append(base / needed(regret_curve(noisy_orders(q, noise_for(q, p, rng), rng), q)))
        outside = top_mask(q, both=False)
        sigma = noise_for(q, p, rng, mask=outside)
        orders = noisy_orders(q, sigma, rng, shuffle_top=True)
        partial.append(base / needed(regret_curve(orders, q)))
        # Check the construction: taste within the top quartile should be at chance.
        s = np.empty(len(q))
        s[orders[0]] = -np.arange(len(q))
        check.append(pairwise_accuracy(s, q, top_mask(q, both=True)))
    g = lambda x: float(np.exp(np.mean(np.log(x))))  # noqa: E731
    return {"p": p, "speedup_full": g(full), "speedup_avoid_bad_only": g(partial), "ratio": g(partial) / g(full),
            "per_task_full": full, "per_task_avoid_bad_only": partial, "taste_within_top_of_one_draw": check}


def speedup_of(score: np.ndarray, Q: np.ndarray) -> dict:
    """Speedup of a fixed predictor. score and Q have shape (tasks, configs)."""
    rng = np.random.default_rng(SEED + 2)
    sp, nd = [], []
    for t in range(Q.shape[0]):
        base = needed(regret_curve(random_orders(Q.shape[1], rng), Q[t]))
        b = needed(regret_curve(fixed_orders(score[t], rng), Q[t]))
        sp.append(base / b)
        nd.append(b)
    return {"speedup_geomean": float(np.exp(np.mean(np.log(sp)))), "per_task": sp, "needed": nd}
