# AdaBoost with Label Noise

[View the experiment](adaboost.py)

The experiment trains decision stumps on 2,000 Hastie examples, then repeats the run after flipping 300 training labels. Both models use the same 10,000 clean test examples.

With clean labels, training error first reached zero at round 4,140, when test error was 9.79%. At round 5,000, test error was **9.74% with clean labels** and **21.40% with flipped labels**.

[View the error curves](q3_results/test_errors.pdf) or [inspect the per-round metrics](q3_results/rounds.csv).

## Run locally

From this directory, run

```bash
python -m pip install -r requirements.txt
python adaboost.py
```
