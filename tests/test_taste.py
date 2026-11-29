import numpy as np
import pytest

from tasterate import bank, lm, search, taste


def test_configs_are_fixed_and_cover_the_space():
    a, b = bank.configs(), bank.configs()
    assert a == b and len(a) == 150
    assert {c["optimizer"] for c in a} == {"sgd", "momentum", "adam"}
    assert all(1e-4 <= c["lr"] <= 1 for c in a)


def test_pairwise_accuracy_bounds():
    t = np.arange(10.0)
    assert taste.pairwise_accuracy(t, t) == 1.0
    assert taste.pairwise_accuracy(-t, t) == 0.0
    assert taste.pairwise_accuracy(np.zeros(10), t) == 0.5


def test_noise_is_calibrated_to_the_requested_taste():
    rng = np.random.default_rng(0)
    truth = rng.normal(size=150)
    for p in (0.6, 0.8):
        sigma = taste.noise_for(truth, p, rng)
        z = (truth - truth.mean()) / truth.std()
        got = np.mean([taste.pairwise_accuracy(z + sigma * rng.normal(size=150), truth) for _ in range(200)])
        assert got == pytest.approx(p, abs=0.01)


def test_a_perfect_ranker_needs_one_experiment_and_random_needs_many():
    rng = np.random.default_rng(1)
    truth = rng.uniform(0.2, 0.9, 150)
    perfect = search.needed(search.regret_curve(search.fixed_orders(truth, rng), truth))
    random = search.needed(search.regret_curve(search.random_orders(150, rng), truth))
    assert perfect == 1 and random > 20


def test_speedup_rises_with_taste():
    rng = np.random.default_rng(2)
    Q = rng.uniform(0.2, 0.9, (2, 150))
    out = search.exchange_rate(Q, ps=(0.5, 0.7, 0.9))
    assert out["speedup_geomean"][0] == 1.0
    assert out["speedup_geomean"][0] < out["speedup_geomean"][1] < out["speedup_geomean"][2]


def test_shuffling_the_top_removes_taste_there_only():
    rng = np.random.default_rng(3)
    truth = rng.normal(size=150)
    orders = search.noisy_orders(truth, 0.0, rng, draws=200, shuffle_top=True)
    inside, outside = [], []
    for o in orders:
        s = np.empty(150)
        s[o] = -np.arange(150)
        inside.append(taste.pairwise_accuracy(s, truth, taste.top_mask(truth, both=True)))
        outside.append(taste.pairwise_accuracy(s, truth, taste.top_mask(truth, both=False)))
    assert np.mean(inside) == pytest.approx(0.5, abs=0.02) and np.mean(outside) == 1.0


def test_language_model_pairs_are_fixed_and_differ_by_two_points():
    rng = np.random.default_rng(4)
    Q = rng.uniform(0.2, 0.9, (6, 150))
    P = lm.pairs(Q)
    assert P == lm.pairs(Q) and len(P) == 240
    names = list(bank.TASKS)
    assert all(abs(Q[names.index(p["task"]), p["x"]] - Q[names.index(p["task"]), p["y"]]) >= 0.02 for p in P)
    assert "Answer with one letter" in lm.prompt("wine", bank.configs()[0], bank.configs()[1])[1]["content"]


def test_one_training_run_is_deterministic():
    data = bank.load_task("wine")
    c = {**bank.configs()[0], "lr": 0.01, "optimizer": "adam", "standardize": True}
    assert bank.train(data, c, 5) == bank.train(data, c, 5)
