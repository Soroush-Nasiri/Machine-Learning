# Wine Classification

[Open the notebook](Wine-Classification.ipynb)

The notebook uses leave-one-out cross-validation on 124 training wines to choose the number of neighbors and the Gaussian kernel bandwidth. It also examines how noise features and prototype selection affect classification.

On the 54 held-out wines, scaling reduced k-NN errors from **15 to 2**. Both LDA and the Gaussian Parzen classifier correctly classified all 54 wines. Adding 100 noise features raised the standardized k-NN error rate from 3.70% to 11.11%.

## Run locally

From this directory, run

```bash
python -m pip install -r requirements.txt
jupyter notebook Wine-Classification.ipynb
```
