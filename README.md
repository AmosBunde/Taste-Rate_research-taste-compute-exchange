# Taste Rate: the exchange rate between research taste and experiments

**If a system is better at telling which experiment will work, how many fewer
experiments does it need?**

Forecasts of how fast AI could speed up AI research depend on research taste: the
ability to tell in advance which experiment is worth running. Taste is usually argued
about and rarely measured, and when it is measured the result is a score with no
conversion into the thing forecasters need, which is experiments saved. This study
builds a setting small enough that the truth is known for every candidate experiment,
and measures the conversion.

- Plan and ten predictions, committed before anything was run: [PLAN.md](PLAN.md)
- Full write-up: [REPORT.md](REPORT.md)
- Verdicts as data: [results/summary.json](results/summary.json)
- The bank of 2,700 training runs: [data/bank.jsonl](data/bank.jsonl)

## Objective

**Of the study.** To draw the curve that turns a taste score into a compute multiplier,
find what moves that curve, and place real predictors on it: rules of thumb, models
fitted to past experiments, and small open-weight language models.

**Of each experiment.**

| | Objective | Decision it informs |
|---|---|---|
| E1 | Measure how far the noise between seeds limits any predictor | What the best possible taste score is on a given benchmark |
| E2 | Draw speedup against taste, for rankers of known taste | How to convert a taste score into experiments saved |
| E2, second part | Remove taste among the good ideas only | Whether to measure ruling out bad ideas or picking the winner |
| E3 | Score a rule of thumb, a model fitted to other tasks, and a model fitted to a few experiments on the same task | What prior knowledge is worth, counted in experiments |
| E4 | Ask small language models, in both orders of every pair | Whether a model has a view or a habit |
| E5 | Put the measured predictors through the search | Whether a taste score predicts acceleration |

## How it works

**The bank.** 150 configurations of a small neural network, each trained on 6 tasks with
3 seeds. A configuration's true quality on a task is its mean test accuracy. A research
idea, in this study, is a configuration.

**Taste** is the share of pairs of configurations a predictor orders correctly: 0.5 is
none, 1.0 is perfect.

**Speedup** is the number of experiments random choice needs to come within one
accuracy point of the best configuration, divided by the number a ranker needs. It is a
compute multiplier.

## What I found

![Speedup against taste, with the measured predictors marked](docs/img/fig1_exchange_rate.png)

| Taste | 0.60 | 0.70 | 0.80 | 0.90 | 0.95 |
|---|---|---|---|---|---|
| Speedup over random choice | 2.0 | 3.7 | 5.8 | 11.8 | 21.5 |

- **The rate is steep and convex.** Each ten points of taste multiplies the speedup by
  more than the last.
- **It differs by an order of magnitude between tasks.** Taste of 0.8 is worth 3 times
  on one task and 26 on another, and both have a single good configuration in 150. What
  differs is how far the best stands above the rest. There is one exchange rate per
  pool of ideas, not one for research.
- **Most of the value is in avoiding bad ideas.** A ranker that tells good from bad and
  cannot choose among the good keeps 59% of the speedup.
- **A taste score did not predict acceleration.** A rule of thumb written before the
  bank existed has less taste than a model fitted to five other tasks (0.71 against
  0.78) and more speedup (6.3 against 4.4 times), because the search is decided by the
  first few choices.
- **Experience of other tasks is worth about eighty experiments.** Twenty experiments on
  a new task give a taste of 0.66; knowledge transferred from other tasks gives 0.78.
- **Small language models show little taste.** Qwen2.5-0.5B answered "A" to every
  question in both orders. Qwen2.5-1.5B scores 0.60 (0.54 to 0.66). The rule of thumb
  scores 0.77 on the same pairs.

![Taste of each predictor, and where the value of taste comes from](docs/img/fig2_predictors.png)

Of ten predictions, six were supported and four were mixed.

**These are toy experiments.** Small networks on tabular tasks are not frontier
research, and nothing here is a forecast. The study is about the instrument: what a
taste measurement has to report before it can be turned into acceleration.

## Reproduce it

Requires Python 3.11 or later and [uv](https://docs.astral.sh/uv/). CPU only.

```
uv sync --extra dev
uv run pytest                          # 8 tests
uv run taste-rate bank                 # 2,700 training runs; resumable; under an hour on four cores
uv run taste-rate judge --model qwen05 # 240 pairs in both orders; resumable
uv run taste-rate judge --model qwen15
uv run taste-rate analyze              # results/results.json and results/summary.json
uv run taste-rate figures
```

The bank and both models' answers are committed, so `analyze` runs without rebuilding
them. Seeds are fixed. Training is on one thread; a different build of PyTorch could
change an accuracy in the last digit.

## Use the instrument on something else

- **Another predictor.** Give `search.speedup_of` a score for every configuration on
  every task and it returns the speedup. `taste.pairwise_accuracy` gives the taste.
- **Another model.** Add its Hugging Face name to `KNOWN` in `src/tasterate/lm.py`. The
  prompt and the both-orders scoring are in the same file.
- **Another bank.** Anything with a table of candidates, repeated outcomes and a
  description of each candidate fits: replace `bank.py`. The search and the taste
  measures take arrays and know nothing about neural networks.

## What is in the repository

| Part | File | What it does |
|---|---|---|
| Bank | `src/tasterate/bank.py` | Tasks, the 150 configurations, one training run, the resumable build |
| Taste | `src/tasterate/taste.py` | Pairwise accuracy, noise calibrated to a chosen taste, the rule of thumb, fitted predictors |
| Search | `src/tasterate/search.py` | Regret curves, experiments needed, the exchange rate, the avoid-bad ranker |
| Language models | `src/tasterate/lm.py` | The pairs, the prompt, scoring from next-token probabilities in both orders |
| Experiments | `src/tasterate/experiments.py` | E1 to E5 and the verdicts |
| Tests | `tests/` | Calibration of the noisy ranker, bounds of the measures, determinism of a run |

## Limits

- Toy experiments; a fixed pool of candidates; one pool, drawn by me.
- The speedups depend on the target (one accuracy point from the best) and on how many
  configurations in the pool fail.
- Six tasks, with a range of an order of magnitude between them.
- Two small language models and one prompt.

## License

MIT.
