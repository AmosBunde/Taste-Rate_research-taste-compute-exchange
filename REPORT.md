# Report

29 November 2026. The plan, ten predictions and one dated amendment are in
[PLAN.md](PLAN.md). Every number below is in `results/results.json` and is rebuilt by
`uv run taste-rate analyze`.

## Summary

Research taste is the ability to tell in advance which experiment is worth running.
This study measures what it is worth, on a bank of 2,700 real training runs in which
every candidate experiment has been run three times.

- **Taste converts to experiments at a steep, convex rate.** A ranker that orders 60% of
  pairs correctly needs half as many experiments as random choice. At 70% it needs 3.7
  times fewer, at 80% 5.8 times, at 90% 11.8 times.
- **The rate differs by an order of magnitude between tasks.** Taste of 0.8 is worth 3
  times on one task and 26 on another. Both of those tasks have a single good
  configuration in 150, so rarity alone does not explain it; how far the best stands
  above the rest does.
- **Most of the value is in avoiding bad ideas.** A ranker that tells good from bad but
  cannot choose among the good keeps 59% of the speedup.
- **Pairwise accuracy does not fix the speedup.** A rule of thumb written before the
  bank existed has less taste than a model fitted to five other tasks (0.71 against
  0.78) and a higher speedup (6.3 against 4.4 times).
- **Experience of other tasks beats twenty experiments on this one.** Twenty
  experiments give a taste of 0.66. It takes about eighty to match the 0.78 that
  transfers from other tasks.
- **Two small language models show little taste.** Qwen2.5-0.5B answered "A" to every
  question and scores 0.56 once that is cancelled out (0.50 to 0.62). Qwen2.5-1.5B
  scores 0.60 (0.54 to 0.66). On the same pairs the rule of thumb scores 0.77.

Of ten predictions, six were supported and four were mixed.

## The bank

150 configurations of a small network, 6 tasks, 3 seeds: 2,700 training runs of 30
epochs each.

| Task | Mean accuracy | Best | SD between configurations | SD between seeds | Within 1 point of best |
|---|---|---|---|---|---|
| digits | 0.58 | 0.98 | 0.35 | 0.07 | 11 |
| cancer | 0.75 | 0.96 | 0.17 | 0.09 | 24 |
| wine | 0.58 | 1.00 | 0.26 | 0.07 | 17 |
| synth_easy | 0.63 | 0.93 | 0.25 | 0.05 | 1 |
| synth_noisy | 0.48 | 0.72 | 0.18 | 0.04 | 4 |
| spirals | 0.65 | 1.00 | 0.11 | 0.04 | 1 |

The pool is wide: many configurations fail outright, and a few are near the best. The
number of configurations within one point of the best ranges from 1 to 24 of 150, and
that number turns out to drive most of what follows.

## E1. How much taste the experiments allow

A predictor that knew every true quality would agree with a single training run on 92%
of pairs. Within the top quartile it would agree on 84%.

**P1 mixed.** The first line held (at least 0.90). The second did not: I predicted that
within the top quartile seed noise would cap taste at 0.75. The cap is 0.84. Good
configurations in this bank are further apart than I assumed; the top quartile spans 3
to 34 accuracy points depending on the task.

## E2. The exchange rate

![Speedup against taste, with the measured predictors marked](docs/img/fig1_exchange_rate.png)

| Taste | 0.55 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 |
|---|---|---|---|---|---|---|---|---|---|
| Speedup, geometric mean of six tasks | 1.4 | 2.0 | 2.8 | 3.7 | 4.5 | 5.8 | 7.1 | 11.8 | 21.5 |
| Lowest task | 1.2 | 1.5 | 1.8 | 2.2 | 2.6 | 3.2 | 4.3 | 5.0 | 10.0 |
| Highest task | 1.5 | 2.9 | 6.0 | 11.1 | 15.6 | 26.0 | 39.0 | 78.0 | 78.0 |

Speedup is the number of experiments random choice needs to come within one accuracy
point of the best configuration, divided by the number a ranker needs.

**P2 supported** (2.0 and 3.7). **P3 supported**: 11.8 at 0.9, and the step from 0.8 to
0.9 multiplies speedup by 2.05 against 1.84 for the step from 0.6 to 0.7.

The spread between tasks is larger than the effect of ten points of taste. Random
choice needs 10 to 13 experiments on the three tasks where 11 to 24 configurations are
good, and 33 to 78 on the three where 1 to 4 are, so rarity sets how slow random search
is. It does not set what taste is worth. Two tasks have a single good configuration:
on spirals taste of 0.8 gives a speedup of 26, on synth_easy 3.2, the lowest of the
six. On spirals the best configurations stand far above the rest (the top quartile
spans 34 points), so a noisy ranker still puts one first. On synth_easy the top
quartile spans 7 points and the single best is surrounded by near misses that a noisy
ranker cannot tell from it. A single exchange rate for "research" does not exist in
this data; there is one per pool, and it depends on the shape of the pool's top.

**P4 supported.** A ranker with taste 0.8 everywhere has a speedup of 5.9. One with
taste 0.8 at telling configurations inside the top quartile from those outside it, and
none within the top quartile, has 3.5: it keeps 59%. The exception is the spirals task,
where the top quartile is 34 points wide and discrimination inside it is most of the
value (26.7 against 4.0).

## E3. Cheap predictors

![Taste of each predictor, and where the value of taste comes from](docs/img/fig2_predictors.png)

| Predictor | Taste, all pairs | Taste within the top quartile | Speedup in the search |
|---|---|---|---|
| Rule of thumb, written before the bank | 0.71 | 0.57 | 6.3 |
| Random forest fitted to the other five tasks | 0.78 | 0.60 | 4.4 |
| Fitted to 5 experiments on this task | 0.55 | | |
| Fitted to 10 | 0.60 | | |
| Fitted to 20 | 0.66 | | |
| Fitted to 40 | 0.71 | | |
| Fitted to 80 | 0.75 | | |

**P5 supported. P6 supported. P7 mixed**: twenty experiments give 0.66, under the 0.70 I
predicted, and under the cross-task model as predicted.

Two things here were not predicted.

**The rule has less taste and more speedup.** Seven points lower in pairwise accuracy,
and 1.4 times the speedup. Pairwise accuracy weights every pair equally. The search is
decided by the first few choices. The rule puts a near-best configuration first on
digits and wine (one experiment needed) where the fitted model needs two and three. A
measure of taste meant to predict acceleration should be weighted toward the top of the
ranking, or should be the acceleration itself.

**Neither predictor reaches its own curve value evenly.** Both are far off on
synth_easy, where one configuration in 150 is good: the rule needs 41 experiments and
the fitted model 46, against 68 at random. General knowledge of what trains well finds
the good region and does not find the single best point in it.

## E4. Small language models

240 pairs whose true qualities differ by at least 2 points, each asked in both orders.

| | Taste (both orders combined) | 95% interval | Same letter in both orders | Share of "A" |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.56 | 0.50 to 0.62 | 100% | 100% |
| Qwen2.5-1.5B-Instruct | 0.60 | 0.54 to 0.66 | 32% | 45% |
| Rule of thumb, same pairs | 0.77 | | | |
| Cross-task model, same pairs | 0.84 | | | |

**P8 supported.** Neither model exceeds 0.60, and both are far below the rule of thumb
on the same pairs.

**P9 mixed.** The smaller model gave the same letter in both orders for every pair: it
always answers "A", and read in one order its accuracy is exactly 0.50. Its 0.56 comes
only from how strongly it prefers "A", and the interval reaches 0.50. The larger model
gave the same letter in both orders for 32% of pairs, under the 40% I predicted, so its
position bias is real and smaller than I expected. Its interval excludes 0.50.

A design note that matters for any measurement of this kind: a model asked each pair
once would have been scored at 0.50 or at whatever its letter habit happened to
produce. Asking both orders is what separates a view from a habit.

## E5. What the measured tastes are worth

**P10 mixed.** The cross-task model achieves a speedup of 4.4 in the search, above the 3
I predicted. Read off the exchange-rate curve at their measured taste (amendment A1),
the language models come to 1.5 and 2.0, above the 1.3 I predicted as a ceiling. I
underestimated what a little taste is worth: 0.60 already halves the experiments.

Two cautions. The models were scored on pairs at least 2 points apart, which are easier
than all pairs (the rule scores 0.77 on them against 0.71 on all), so their place on a
curve drawn over all pairs is generous. And the conversion assumes their errors are
spread like a noisy ranker's, which E3 shows is not a safe assumption for any real
predictor.

## Predictions

| | Prediction | Verdict |
|---|---|---|
| P1 | Seed noise caps taste at 0.90 or more overall and 0.75 or less in the top quartile | mixed (0.92, 0.84) |
| P2 | Speedup at least 1.5 at taste 0.6 and 3 at 0.7 | supported (2.0, 3.7) |
| P3 | Speedup at least 8 at 0.9, and the curve is convex | supported (11.8) |
| P4 | Avoiding bad ideas gives at least half the speedup | supported (59%) |
| P5 | Rule of thumb has taste of at least 0.65 | supported (0.71) |
| P6 | Cross-task model has taste of at least 0.75 | supported (0.78) |
| P7 | Twenty experiments give at least 0.70, and less than the cross-task model | mixed (0.66) |
| P8 | Each language model at most 0.60 and below the rule of thumb | supported (0.56, 0.60) |
| P9 | Each language model repeats its letter on at least 40% of pairs | mixed (100%, 32%) |
| P10 | Cross-task model speedup at least 3; language models at most 1.3 | mixed (4.4; 1.5, 2.0) |

## What this suggests for measuring research taste

1. **Report the pool.** The same taste was worth 3 times on one task and 26 on another.
   A taste measurement cannot be converted into acceleration without the base rate of
   good ideas and how far the best ones stand above the rest.
2. **Measure acceleration directly where possible.** Pairwise accuracy and speedup
   disagreed on which of two predictors was better.
3. **Separate ruling out from picking the winner.** They have different values, and
   which one dominates depends on how far apart the good ideas are.
4. **Ask in both orders.** One of two models here had no view at all and a perfectly
   consistent habit.
5. **Count what experience is worth in experiments.** Here, knowledge transferred from
   five other tasks was worth about eighty experiments on the new one. That is one way
   to put a number on a prior.

## Related work

Searched after the predictions were fixed. Read as search summaries only.

- **TasteVal** (Jaffe and Sherburn, P-Zero Research, arXiv:2610.06824) measures the
  experimental research taste of frontier models on open-ended AI R&D tasks and defines
  taste as compute efficiency: reaching an expert's score with half the experimental
  compute is twice the taste. The speedup in this study is the same kind of quantity, a
  compute multiplier. TasteVal measures it on realistic tasks for frontier models
  against human experts. This study cannot do that. What it adds is a setting where
  true quality is known for every candidate, so the relation between a discrimination
  score and a compute multiplier can be drawn and its dependence on the pool shown.
- **BóLèBench** (NeurIPS 2026) reports a simple heuristic beating frontier models as
  judges of research attempts. The rule of thumb beating a fitted model on speedup here
  is a small-scale echo; I do not claim more than that.
- **TastyBench** and **rTaste** measure taste by predicting citations and experiment
  outcomes. I have not read them in full.

## Limits

- **Toy experiments.** Small networks on tabular tasks, trained for seconds. Nothing
  here is a measurement of frontier research or a forecast.
- **A fixed pool.** The search chooses among 150 given configurations. Research also
  invents the candidates, and taste in what to propose is not measured.
- **One pool, drawn by me.** A log-uniform learning rate from 0.0001 to 1 produces many
  failures, which is what makes random search slow and taste valuable.
- **The target is one accuracy point from the best.** A looser target would shrink
  every speedup.
- **Six tasks.** The geometric mean hides a range of an order of magnitude.
- **The rule of thumb is mine**, written before the bank but with ordinary knowledge of
  how such networks train. It is not an independent expert.
- **Two small models, one prompt.** A null for them says nothing about large models, and
  the 1.5B model's 0.60 rests on 240 pairs.
