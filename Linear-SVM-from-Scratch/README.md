# Linear SVM from Scratch

[Open the notebook](Linear-SVM-from-Scratch.ipynb)

The notebook derives the hinge-loss subgradient, checks it with finite differences and trains a linear classifier on the Wisconsin Diagnostic Breast Cancer dataset.

Both implementations made the same predictions on all 114 test examples, with **97.37% accuracy**. Their training objectives differed by about 0.00000803.

## Run locally

From this directory, run

```bash
python -m pip install -r requirements.txt
jupyter notebook Linear-SVM-from-Scratch.ipynb
```
