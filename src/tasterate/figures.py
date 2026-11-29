"""Figures, drawn from results/results.json."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .bank import ROOT

INK, ACCENT, SOFT, GRID = "#1F2E43", "#BA3D1A", "#8A94A6", "#E3E6EB"
IMG = ROOT / "docs" / "img"
LM = {"qwen05": "Qwen2.5-0.5B", "qwen15": "Qwen2.5-1.5B", "smol17": "SmolLM2-1.7B"}


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(SOFT)
    ax.spines["bottom"].set_color(SOFT)
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw_all():
    r = json.loads((ROOT / "results" / "results.json").read_text())
    IMG.mkdir(parents=True, exist_ok=True)
    e2, e3, e4, e5 = r["e2"], r["e3"], r["e4"], r["e5"]

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    p = np.array(e2["p"])
    ax.fill_between(p, e2["speedup_min"], e2["speedup_max"], color=SOFT, alpha=0.25, label="Range over six tasks")
    ax.plot(p, e2["speedup_geomean"], "-o", color=INK, label="Ranker of known taste (geometric mean)")
    marks = [("Rule of thumb", e3["rule_of_thumb"]["accuracy"], e5["rule_of_thumb"]["speedup_geomean"]),
             ("Fitted to other tasks", e3["cross_task"]["accuracy"], e5["cross_task"]["speedup_geomean"])]
    for k, v in e4.items():
        if v.get("complete"):
            marks.append((LM[k], v["pairwise_accuracy"], e5["language_models"][k]["speedup_from_curve"]))
    for name, x, y in marks:
        ax.plot(x, y, "s", color=ACCENT, markersize=7)
        ax.annotate(name, (x, y), xytext=(6, -3), textcoords="offset points", fontsize=8, color=INK)
    ax.set_yscale("log")
    ax.set_xlabel("Taste: share of pairs of experiments ordered correctly", fontsize=9, color=INK)
    ax.set_ylabel("Speedup: experiments needed at random / with the ranker", fontsize=9, color=INK)
    ax.set_title("The exchange rate between taste and experiments", fontsize=10.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(IMG / "fig1_exchange_rate.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    names = ["Rule of thumb", "Fitted to\nother tasks"] + [f"{x['n']} experiments\non this task" for x in e3["in_task"]]
    vals = [e3["rule_of_thumb"]["accuracy"], e3["cross_task"]["accuracy"]] + [x["accuracy"] for x in e3["in_task"]]
    cols = [INK, INK] + [SOFT] * len(e3["in_task"])
    for k, v in e4.items():
        if v.get("complete"):
            names.append(LM[k]); vals.append(v["pairwise_accuracy"]); cols.append(ACCENT)
    x = np.arange(len(vals))
    ax.bar(x, vals, color=cols, width=0.65)
    ax.axhline(0.5, color=ACCENT, linewidth=0.8, linestyle="--")
    ax.axhline(r["e1"]["all_pairs"], color=INK, linewidth=0.8, linestyle=":")
    ax.text(len(vals) - 0.5, r["e1"]["all_pairs"] + 0.01, "ceiling set by seed noise", ha="right", fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=7.5)
    ax.set_ylim(0.4, 1.0)
    ax.set_ylabel("Pairwise accuracy", fontsize=9, color=INK)
    ax.set_title("How much taste each predictor has", fontsize=10.5, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    ab = r["e2_avoid_bad"]
    ax.bar([0, 1], [ab["speedup_full"], ab["speedup_avoid_bad_only"]], color=[INK, SOFT], width=0.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Taste 0.8 on every pair", "Taste 0.8 for telling good from bad,\nnone among the good"], fontsize=8.5)
    ax.set_ylabel("Speedup over random choice", fontsize=9, color=INK)
    ax.set_title("Where the value of taste comes from", fontsize=10.5, color=INK, loc="left")
    _style(ax)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(IMG / "fig2_predictors.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("drew 2 figures")
