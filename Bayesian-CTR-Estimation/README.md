# Bayesian CTR Estimation

[The notebook](Bayesian-CTR-Estimation.ipynb) compares two systems with very different sample sizes. System A received one click in one impression and system B received 30 clicks in 100 impressions. All observations and simulation parameters are defined in the notebook.

| Part | Work |
| --- | --- |
| a | Compare maximum likelihood estimates with Beta posteriors under a uniform prior. |
| b | Use posterior means and medians to minimize squared and absolute error. |
| c | Compute the probability that A has a higher click-through rate and compare Thompson sampling with greedy selection. |
| d | Measure how quickly new observations overcome misleading priors of different strengths. |

The posterior probability that A has a higher click-through rate is **90.6%**. In 500 simulated runs of 500 impressions each, Thompson sampling averaged **195.74 clicks** per run and greedy selection averaged **190.65**. The simulation assumes true click-through rates of 40% for A and 30% for B.
