# Delivery Time Regression

[The notebook](Delivery-Time-Regression.ipynb) predicts delivery time from distance, traffic, and preparation time. Each of the two datasets contains 2,000 orders, split into 1,600 training and 400 test examples.

| Part | Work |
| --- | --- |
| a | Fit linear models with squared and absolute loss. Compare residuals and refit after filtering unusually late orders from the training set. |
| b | Derive the two losses from Gaussian and Laplace noise models. |
| c | Estimate how residual variance changes with traffic and fit a weighted regression. |
| d | Explain how a 90th-percentile forecast could help flag orders at risk of delay. |

On the constant-variance dataset, the median regression had a test MAE of **3.293 minutes**, compared with **3.325 minutes** for least squares. On the second dataset, residual standard deviation rose from **4.86 minutes** in light traffic to **7.86 minutes** in heavy traffic.
