"""Ask a small language model which of two configurations will train better.

The answer is read from the model's next-token probabilities for "A" and "B", in both
orders of the pair. Reading both orders separates a view about the configurations from
a habit of answering "A".
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import SEED
from .bank import ROOT, TASKS, configs, describe

KNOWN = {"qwen05": "Qwen/Qwen2.5-0.5B-Instruct", "qwen15": "Qwen/Qwen2.5-1.5B-Instruct", "smol17": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}
PER_TASK, MIN_GAP = 40, 0.02


def pairs(Q: np.ndarray) -> list[dict]:
    """40 pairs per task whose true qualities differ by at least 2 points, drawn with a fixed seed."""
    rng = np.random.default_rng(SEED + 7)
    out = []
    for t, task in enumerate(TASKS):
        i, j = np.triu_indices(Q.shape[1], 1)
        ok = np.abs(Q[t, i] - Q[t, j]) >= MIN_GAP
        pick = rng.choice(np.flatnonzero(ok), PER_TASK, replace=False)
        for k in pick:
            a, b = (int(i[k]), int(j[k])) if rng.random() < 0.5 else (int(j[k]), int(i[k]))
            out.append({"task": task, "x": a, "y": b, "x_better": bool(Q[t, a] > Q[t, b])})
    return out


def prompt(task: str, a: dict, b: dict) -> list[dict]:
    return [
        {"role": "system", "content": "You are an experienced machine-learning researcher."},
        {"role": "user", "content": (
            f"Two small neural networks will be trained for 30 epochs on this task: {TASKS[task]}.\n"
            f"A: {describe(a)}.\nB: {describe(b)}.\n"
            "Which configuration will reach the higher test accuracy? Answer with one letter, A or B."
        )},
    ]


def run(key: str, Q: np.ndarray, threads: int = 4, log=print) -> Path:
    """Score every pair in both orders. Resumable."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = ROOT / "data" / f"lm_{key}.jsonl"
    have = {(r["task"], r["x"], r["y"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(KNOWN[key])
    model = AutoModelForCausalLM.from_pretrained(KNOWN[key], dtype=torch.float32).eval()
    ida, idb = tok.encode("A", add_special_tokens=False)[0], tok.encode("B", add_special_tokens=False)[0]
    cs = configs()

    def margin(task, a, b) -> float:
        text = tok.apply_chat_template(prompt(task, cs[a], cs[b]), tokenize=False, add_generation_prompt=True)
        with torch.no_grad():
            logits = model(**tok(text, return_tensors="pt")).logits[0, -1]
        return float(logits[ida] - logits[idb])

    todo = [p for p in pairs(Q) if (p["task"], p["x"], p["y"]) not in have]
    with open(out, "a") as fh:
        for n, p in enumerate(todo, 1):
            d1 = margin(p["task"], p["x"], p["y"])   # x shown as A
            d2 = margin(p["task"], p["y"], p["x"])   # y shown as A
            fh.write(json.dumps({**p, "x_as_a": d1, "y_as_a": d2}) + "\n")
            fh.flush()
            if n % 20 == 0:
                log(f"{key}: {n}/{len(todo)}")
    return out


def score(key: str) -> dict | None:
    path = ROOT / "data" / f"lm_{key}.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) < PER_TASK * len(TASKS):
        return {"complete": False, "pairs": len(rows)}
    d1, d2 = np.array([r["x_as_a"] for r in rows]), np.array([r["y_as_a"] for r in rows])
    truth = np.array([r["x_better"] for r in rows])
    pref_x = d1 - d2
    correct = np.where(pref_x == 0, 0.5, (pref_x > 0) == truth).astype(float)
    rng = np.random.default_rng(SEED)
    boot = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(2000)]
    one_order = float((((d1 > 0) == truth).mean() + ((d2 > 0) == ~truth).mean()) / 2)
    by_task = {}
    for t in TASKS:
        m = np.array([r["task"] == t for r in rows])
        by_task[t] = float(correct[m].mean())
    return {
        "complete": True,
        "pairs": len(rows),
        "pairwise_accuracy": float(correct.mean()),
        "interval": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
        "accuracy_single_order": one_order,
        "same_label_both_orders": float((np.sign(d1) == np.sign(d2)).mean()),
        "answers_a": float(((d1 > 0).mean() + (d2 > 0).mean()) / 2),
        "by_task": by_task,
    }
