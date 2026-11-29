"""A bank of real experiments: small networks trained under many configurations.

Each row of the bank is one training run: a task, a configuration, a seed and the test
accuracy it reached. The bank is the ground truth for everything else. A "research
idea" in this study is a configuration; whether it is a good idea is what the bank says.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import SEED

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "data" / "bank.jsonl"
N_CONFIGS, N_SEEDS, EPOCHS = 150, 3, 30

TASKS = {
    "digits": "handwritten digits, 8x8 pixel images, 10 classes, 1,797 examples",
    "cancer": "breast cancer diagnosis from 30 measurements, 2 classes, 569 examples",
    "wine": "wine cultivar from 13 chemical measurements, 3 classes, 178 examples",
    "synth_easy": "synthetic, 20 features of which 10 informative, 5 classes, 1,500 examples, no label noise",
    "synth_noisy": "synthetic, 20 features of which 5 informative, 5 classes, 1,500 examples, 20% of labels flipped",
    "spirals": "two interleaved spirals in the plane, 2 classes, 1,200 examples",
}
SPACE = {
    "depth": [1, 2, 3, 4],
    "width": [8, 32, 128],
    "optimizer": ["sgd", "momentum", "adam"],
    "weight_decay": [0.0, 1e-4, 1e-2],
    "dropout": [0.0, 0.2, 0.5],
    "batch_size": [16, 64, 256],
    "activation": ["relu", "tanh"],
    "standardize": [True, False],
}


def configs() -> list[dict]:
    """150 configurations, drawn once from the space with a fixed seed."""
    rng = np.random.default_rng(SEED)
    out = []
    for i in range(N_CONFIGS):
        c = {k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()}
        c["lr"] = float(10 ** rng.uniform(-4, 0))
        c["id"] = i
        out.append(c)
    return out


def load_task(name: str):
    from sklearn import datasets
    from sklearn.model_selection import train_test_split

    if name == "digits":
        X, y = datasets.load_digits(return_X_y=True)
    elif name == "cancer":
        X, y = datasets.load_breast_cancer(return_X_y=True)
    elif name == "wine":
        X, y = datasets.load_wine(return_X_y=True)
    elif name == "synth_easy":
        X, y = datasets.make_classification(1500, 20, n_informative=10, n_classes=5, n_clusters_per_class=1, random_state=1)
    elif name == "synth_noisy":
        X, y = datasets.make_classification(1500, 20, n_informative=5, n_classes=5, n_clusters_per_class=1, flip_y=0.2, random_state=2)
    elif name == "spirals":
        rng = np.random.default_rng(3)
        n = 600
        t = np.sqrt(rng.uniform(0, 1, n)) * 3 * np.pi
        a = np.c_[t * np.cos(t), t * np.sin(t)] + rng.normal(0, 0.4, (n, 2))
        X, y = np.r_[a, -a], np.r_[np.zeros(n), np.ones(n)].astype(int)
    else:
        raise ValueError(name)
    return train_test_split(X.astype(np.float32), y.astype(np.int64), test_size=0.3, random_state=0, stratify=y)


def train(task_data, c: dict, seed: int) -> float:
    """Train one network and return its test accuracy."""
    import torch
    from torch import nn

    Xtr, Xte, ytr, yte = task_data
    if c["standardize"]:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    torch.manual_seed(seed)
    act = nn.ReLU if c["activation"] == "relu" else nn.Tanh
    layers, d = [], Xtr.shape[1]
    for _ in range(c["depth"]):
        layers += [nn.Linear(d, c["width"]), act()]
        if c["dropout"]:
            layers.append(nn.Dropout(c["dropout"]))
        d = c["width"]
    net = nn.Sequential(*layers, nn.Linear(d, int(ytr.max()) + 1))
    if c["optimizer"] == "adam":
        opt = torch.optim.Adam(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    else:
        opt = torch.optim.SGD(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"], momentum=0.9 if c["optimizer"] == "momentum" else 0.0)
    X, y = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(EPOCHS):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), c["batch_size"]):
            idx = perm[i : i + c["batch_size"]]
            opt.zero_grad()
            loss = loss_fn(net(X[idx]), y[idx])
            if not torch.isfinite(loss):
                break
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = net(torch.from_numpy(Xte)).argmax(1).numpy()
    return float((pred == yte).mean())


def build(only: list[str] | None = None, log=print) -> None:
    """Run every (task, configuration, seed) not already in the bank. Resumable."""
    import torch

    torch.set_num_threads(1)
    have = set()
    if BANK.exists():
        have = {(r["task"], r["config"], r["seed"]) for r in map(json.loads, BANK.read_text().splitlines())}
    BANK.parent.mkdir(exist_ok=True)
    cs = configs()
    t0 = time.time()
    with open(BANK, "a") as fh:
        for task in only or TASKS:
            data = load_task(task)
            for c in cs:
                for s in range(N_SEEDS):
                    if (task, c["id"], s) in have:
                        continue
                    acc = train(data, c, 1000 * s + c["id"])
                    fh.write(json.dumps({"task": task, "config": c["id"], "seed": s, "accuracy": acc}) + "\n")
                fh.flush()
            log(f"{task} done at {time.time() - t0:.0f}s")


def load() -> np.ndarray:
    """Accuracy as an array of shape (tasks, configurations, seeds)."""
    A = np.full((len(TASKS), N_CONFIGS, N_SEEDS), np.nan)
    names = list(TASKS)
    for r in map(json.loads, BANK.read_text().splitlines()):
        A[names.index(r["task"]), r["config"], r["seed"]] = r["accuracy"]
    if np.isnan(A).any():
        raise RuntimeError(f"the bank is incomplete: {int(np.isnan(A).sum())} runs missing")
    return A


def describe(c: dict) -> str:
    """A configuration in words, as a person would write it in a proposal."""
    layers = "1 hidden layer" if c["depth"] == 1 else f"{c['depth']} hidden layers"
    opt = {"sgd": "plain SGD", "momentum": "SGD with momentum 0.9", "adam": "Adam"}[c["optimizer"]]
    return (
        f"{layers} of {c['width']} units, {c['activation']} activation, {opt}, learning rate {c['lr']:.2g}, "
        f"batch size {c['batch_size']}, weight decay {c['weight_decay']:g}, dropout {c['dropout']:g}, "
        f"inputs {'standardized' if c['standardize'] else 'not standardized'}"
    )
