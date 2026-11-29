# Plan

Written and committed on 29 November 2026, before the experiment bank was built and
before any model was asked anything. This file is not edited after a result is in.
Changes are added at the bottom as dated amendments.

## Question

Forecasts of how fast AI could speed up AI research turn on a quantity that is rarely
measured: research taste, the ability to tell in advance which experiment is worth
running. If a system picks better experiments, it needs fewer of them. **How many
fewer? What is the exchange rate between taste and the number of experiments run, and
what limits it?**

This study measures that exchange rate at a scale where the ground truth can be known:
a bank of real training runs in which every candidate experiment has been run, several
times. It then measures the taste of things that could do the choosing: rules of thumb,
models fitted to past experiments, and small open-weight language models.

It is a study of a method on toy experiments. It makes no forecast.

## Design

**The bank.** 150 configurations of a small neural network (depth, width, optimizer,
learning rate, weight decay, dropout, batch size, activation, input standardization),
drawn once with a fixed seed, each trained on 6 classification tasks with 3 seeds: 2,700
training runs. The outcome is test accuracy. A configuration's **true quality** on a
task is its mean accuracy over the 3 seeds. A "research idea" here is a configuration.

**Taste.** For a pair of configurations on the same task with different true quality,
a predictor names the one it expects to be better. **Pairwise accuracy** is the share
of pairs it gets right. 0.5 is no taste, 1.0 is perfect.

**The search.** A researcher has a pool of 150 untried configurations on a task and a
budget of `b` experiments. With a ranker, they run the `b` configurations it ranks
highest. Without one, they run `b` at random. The outcome is **regret**: the best true
quality in the pool minus the best among those run. **Experiments needed** is the
smallest `b` at which expected regret is at most 1 accuracy point. **Speedup** of a
ranker is experiments needed at random divided by experiments needed with the ranker.

**A ranker of known taste.** True quality plus Gaussian noise, with the noise level set
so that its pairwise accuracy on the task equals a chosen value `p`. This gives the
exchange rate as a curve: speedup against `p`.

## Definitions fixed in advance

- Pairs: all pairs of configurations on a task whose true qualities differ. Pooled over
  tasks with equal weight per task.
- Top quartile: the 37 configurations of highest true quality on a task.
- Expectations over ranker noise and random choice: 2,000 draws, seed 20261129.
- Intervals: bootstrap over configurations within task, 2,000 draws. For language
  models, over the sampled pairs.
- Language-model pairs: 40 pairs per task, 240 in all, sampled with a fixed seed among
  pairs whose true qualities differ by at least 2 points. Each pair is asked in both
  orders. The model's choice is the option whose label has the higher next-token
  probability, averaged over the two orders, so a model that always answers "A" scores
  0.5.

## What I knew before writing this

- General knowledge of how such networks train: very high or very low learning rates
  fail, Adam is forgiving, standardizing inputs helps.
- To time the code I trained one fixed configuration, which is not one of the 150, once
  on each task and looked only at the seconds taken.
- I have run nothing else. I have not searched the literature before writing the
  predictions. Related work is searched afterwards and reported in REPORT.md.

## Experiments and predictions

### E1. How much taste do the experiments allow?

Experiments are noisy: the same configuration gives different results under different
seeds. A predictor that knew every true quality would still disagree with a single run.

- **P1.** The pairwise accuracy of true quality against a single seed's result is at
  least 0.90 over all pairs, and at most 0.75 over pairs within the top quartile. Taste
  is easiest to have where it matters least.

### E2. The exchange rate

Speedup as a function of pairwise accuracy `p`, from 0.5 to 0.95.

- **P2.** Speedup is at least 1.5 at `p` = 0.6 and at least 3 at `p` = 0.7.
- **P3.** Speedup is at least 8 at `p` = 0.9, and the curve is convex: the step from 0.8
  to 0.9 multiplies speedup by more than the step from 0.6 to 0.7.
- **P4.** Most of the value of taste is in avoiding bad ideas. A ranker with `p` = 0.8
  on pairs that include a configuration outside the top quartile, and no taste at all
  within the top quartile, achieves at least half the speedup of a ranker with `p` =
  0.8 everywhere.

### E3. The taste of cheap predictors

- **P5.** A fixed rule of thumb (prefer Adam, a learning rate near 0.003, standardized
  inputs, moderate width; defined in code before the bank is built) has a pairwise
  accuracy of at least 0.65.
- **P6.** A model fitted to the other five tasks' results (a random forest on the
  configuration; leave one task out) has a pairwise accuracy of at least 0.75 on the
  held-out task: taste transfers across tasks.
- **P7.** A model fitted to 20 experiments on the same task reaches a pairwise accuracy
  of at least 0.70 on the remaining configurations, and is below the cross-task model:
  twenty experiments buy less taste than experience of other tasks.

### E4. The taste of small language models

Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, as compute allows, asked in words
which of two configurations will reach the higher test accuracy on a described task.

- **P8.** Each model's pairwise accuracy is at most 0.60, and each is below the rule of
  thumb.
- **P9.** Each model shows position bias: it gives the same label in both orders of a
  pair, which means it changed its answer about the configurations, for at least 40% of
  pairs.

### E5. What the measured tastes are worth

- **P10.** Put through the search, the cross-task model achieves a speedup of at least
  3, and neither language model achieves a speedup above 1.3.

"Supported" means every numeric line of the prediction holds; "mixed" means some do;
"not supported" means none does. A prediction about a model that was not run is "not
tested".

## What would change my mind

- If P2 and P3 fail low, taste at these levels buys little and the number of
  experiments is the binding quantity in a search like this one.
- If P4 fails, discriminating among good ideas matters more than I think, and a
  measure of taste should be weighted toward the top.
- If P8 fails high, small models carry usable priors about training, and the same
  instrument is worth running on large ones.

## Limits known in advance

- Tiny networks on tabular tasks are not frontier research. The search is a choice from
  a fixed pool; real research also invents the pool.
- One pool of 150, drawn by me. The share of good configurations in it sets how hard
  random search is, and so sets the speedups.
- Taste is measured as a ranking. Research taste also covers which question to ask,
  which this study does not touch.
- The language models are small. A null result says nothing about large models.

## Amendments

### A1, 29 November 2026, while the bank was being built

Written with 423 of 2,700 training runs complete. I had looked at no accuracy and had
asked no language model anything.

P10 says the language models are "put through the search". The search needs a ranking
of all 150 configurations on a task, and a language model answers 240 sampled pairs,
which is not a ranking. I fix the meaning now: a language model's speedup is read off
the E2 exchange-rate curve at its measured pairwise accuracy, as the speedup of a
ranker with that much taste. This assumes its errors are spread like the noisy
ranker's. The rule of thumb and the cross-task model give a full ranking and are put
through the search directly, as planned. No numeric line changes.
