# Transaction Fraud Detection

[The notebook](Transaction-Fraud-Detection.ipynb) trains a logistic regression classifier on 10,000 balanced transactions and evaluates it on a balanced test set and two test sets with 1% fraud.

| Part | Work |
| --- | --- |
| a | Adjust the predicted odds for the change in fraud prevalence from 50% to 1%. |
| b | Derive a rejection threshold from a €20 false alarm cost and a €1,000 missed fraud cost. |
| c | Compare precision, recall, F1, log loss, and total cost across decision rules. |
| d | Check how changes in fraudulent transactions affect the classifier at the same fraud rate. |

On the deployment test set, lowering the threshold on adjusted probabilities from 50% to **1.96%** reduced total cost from **€25,060** to **€6,860**. At that threshold, recall fell from **96%** to **9%** when fraud patterns changed.
