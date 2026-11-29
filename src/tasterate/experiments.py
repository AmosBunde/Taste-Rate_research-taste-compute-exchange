"""E1 to E5 of PLAN.md, and the verdicts on its ten predictions."""
from __future__ import annotations

import json

import numpy as np

from . import SEED, lm, search, taste
from .bank import ROOT, TASKS, configs, load

RESULTS = ROOT / "results"


def _pooled(fn, Q) -> float:
    return float(np.mean([fn(t) for t in range(Q.shape[0])]))


def run_all() -> dict:
    A = load()
    Q = A.mean(axis=2)
    cs = configs()
    names = list(TASKS)
    res = {"bank": {
        "runs": int(A.size),
        "mean_accuracy": {n: float(Q[t].mean()) for t, n in enumerate(names)},
        "best_accuracy": {n: float(Q[t].max()) for t, n in enumerate(names)},
        "sd_between_configs": {n: float(Q[t].std()) for t, n in enumerate(names)},
        "sd_between_seeds": {n: float(np.sqrt(A[t].var(axis=1, ddof=1).mean())) for t, n in enumerate(names)},
        "within_one_point_of_best": {n: int((Q[t] >= Q[t].max() - 0.01).sum()) for t, n in enumerate(names)},
        "at_chance_or_failed": {n: int((Q[t] <= 1.0 / len(np.unique(np.round(Q[t], 3))) ).sum()) for t, n in enumerate(names)},
    }}

    # E1: the ceiling that seed noise puts on taste.
    def ceiling(mask_both):
        vals = []
        for t in range(Q.shape[0]):
            m = None if mask_both is None else taste.top_mask(Q[t], both=mask_both)
            vals.append(np.mean([taste.pairwise_accuracy(A[t, :, s], Q[t], m) for s in range(A.shape[2])]))
        return float(np.mean(vals))

    res["e1"] = {"all_pairs": ceiling(None), "within_top_quartile": ceiling(True), "with_one_outside_top": ceiling(False),
                 "top_quartile_spread": {n: float(np.sort(Q[t])[-taste.TOP:].max() - np.sort(Q[t])[-taste.TOP:].min()) for t, n in enumerate(names)}}

    # E2: the exchange rate.
    res["e2"] = search.exchange_rate(Q)
    res["e2_avoid_bad"] = search.avoid_bad(Q)

    # E3: cheap predictors.
    rule = np.tile(np.array([taste.rule_of_thumb(c) for c in cs]), (Q.shape[0], 1))
    cross = taste.cross_task(Q)

    def acc(S, mask_both=None):
        return _pooled(lambda t: taste.pairwise_accuracy(S[t], Q[t], None if mask_both is None else taste.top_mask(Q[t], both=mask_both)), Q)

    res["e3"] = {
        "rule_of_thumb": {"accuracy": acc(rule), "within_top_quartile": acc(rule, True), "by_task": {n: taste.pairwise_accuracy(rule[t], Q[t]) for t, n in enumerate(names)}},
        "cross_task": {"accuracy": acc(cross), "within_top_quartile": acc(cross, True), "by_task": {n: taste.pairwise_accuracy(cross[t], Q[t]) for t, n in enumerate(names)}},
        "in_task": [taste.in_task(A, n) for n in (5, 10, 20, 40, 80)],
    }

    # E4: language models.
    res["e4"] = {k: lm.score(k) for k in lm.KNOWN if lm.score(k)}
    P = lm.pairs(Q)
    t_idx = np.array([names.index(p["task"]) for p in P])
    x, y = np.array([p["x"] for p in P]), np.array([p["y"] for p in P])
    xb = np.array([p["x_better"] for p in P])
    res["e4_same_pairs"] = {
        "rule_of_thumb": float(((rule[t_idx, x] > rule[t_idx, y]) == xb).mean()),
        "cross_task": float(((cross[t_idx, x] > cross[t_idx, y]) == xb).mean()),
        "pairs": len(P),
    }

    # E5: what the measured tastes are worth in the search.
    curve_p, curve_s = np.array(res["e2"]["p"]), np.array(res["e2"]["speedup_geomean"])
    res["e5"] = {"rule_of_thumb": search.speedup_of(rule, Q), "cross_task": search.speedup_of(cross, Q), "language_models": {}}
    for k, v in res["e4"].items():
        if v.get("complete"):
            # A model answered sampled pairs, not a ranking of the pool, so its speedup is read
            # off the exchange-rate curve at its measured accuracy (PLAN.md, amendment A1).
            res["e5"]["language_models"][k] = {
                "speedup_from_curve": float(np.interp(max(v["pairwise_accuracy"], 0.5), curve_p, curve_s)),
                "upper": float(np.interp(max(v["interval"][1], 0.5), curve_p, curve_s)),
            }
    return res


def verdicts(res: dict) -> dict:
    def v(lines):
        return "supported" if all(lines) else ("mixed" if any(lines) else "not supported")

    e2 = dict(zip(res["e2"]["p"], res["e2"]["speedup_geomean"]))
    e3, e4, e5 = res["e3"], res["e4"], res["e5"]
    it20 = next(x for x in e3["in_task"] if x["n"] == 20)["accuracy"]
    done = {k: x for k, x in e4.items() if x.get("complete")}
    P = {
        "P1": (v([res["e1"]["all_pairs"] >= 0.90, res["e1"]["within_top_quartile"] <= 0.75]), res["e1"]),
        "P2": (v([e2[0.6] >= 1.5, e2[0.7] >= 3]), {"0.6": e2[0.6], "0.7": e2[0.7]}),
        "P3": (v([e2[0.9] >= 8, e2[0.9] / e2[0.8] > e2[0.7] / e2[0.6]]), {"0.9": e2[0.9], "step_0.8_to_0.9": e2[0.9] / e2[0.8], "step_0.6_to_0.7": e2[0.7] / e2[0.6]}),
        "P4": (v([res["e2_avoid_bad"]["ratio"] >= 0.5]), {k: res["e2_avoid_bad"][k] for k in ("speedup_full", "speedup_avoid_bad_only", "ratio")}),
        "P5": (v([e3["rule_of_thumb"]["accuracy"] >= 0.65]), {"accuracy": e3["rule_of_thumb"]["accuracy"]}),
        "P6": (v([e3["cross_task"]["accuracy"] >= 0.75]), {"accuracy": e3["cross_task"]["accuracy"]}),
        "P7": (v([it20 >= 0.70, it20 < e3["cross_task"]["accuracy"]]), {"in_task_20": it20, "cross_task": e3["cross_task"]["accuracy"]}),
    }
    if done:
        rule_same = res["e4_same_pairs"]["rule_of_thumb"]
        P["P8"] = (v([x["pairwise_accuracy"] <= 0.60 and x["pairwise_accuracy"] < rule_same for x in done.values()]),
                   {**{k: x["pairwise_accuracy"] for k, x in done.items()}, "rule_of_thumb_same_pairs": rule_same})
        P["P9"] = (v([x["same_label_both_orders"] >= 0.40 for x in done.values()]), {k: x["same_label_both_orders"] for k, x in done.items()})
        P["P10"] = (v([e5["cross_task"]["speedup_geomean"] >= 3, all(x["speedup_from_curve"] <= 1.3 for x in e5["language_models"].values())]),
                    {"cross_task": e5["cross_task"]["speedup_geomean"], **{k: x["speedup_from_curve"] for k, x in e5["language_models"].items()}})
    else:
        for k in ("P8", "P9", "P10"):
            P[k] = ("not tested", {})
    out = {k: {"verdict": a, "observed": b} for k, (a, b) in P.items()}
    return {"models_run": sorted(done), "predictions": out, "count": {k: sum(1 for x in out.values() if x["verdict"] == k) for k in ("supported", "mixed", "not supported", "not tested")}}


def write() -> dict:
    res = run_all()
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    s = verdicts(res)
    (RESULTS / "summary.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    return s
