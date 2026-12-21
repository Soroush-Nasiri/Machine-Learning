# Decision Trees and SVMs

[Open the notebook](Decision-Trees-and-SVMs.ipynb)

The notebook fits decision trees, linear SVMs and RBF SVMs on three synthetic datasets. It selects hyperparameters on validation data and measures how shuffling each coordinate affects validation accuracy.

| Test accuracy | Decision tree | Linear SVM | RBF SVM |
| --- | ---: | ---: | ---: |
| Blobs | 98.61% | 98.61% | 98.61% |
| Moons | 88.89% | 83.33% | 94.44% |
| Circles | 97.22% | 54.17% | 100.00% |

On circles, the RBF SVM made two fewer errors than the tree on 72 test points. The paired bootstrap intervals for the RBF advantage over the tree included zero on all three datasets.

## Run locally

From this directory, run

```bash
python -m pip install -r requirements.txt
jupyter notebook Decision-Trees-and-SVMs.ipynb
```
