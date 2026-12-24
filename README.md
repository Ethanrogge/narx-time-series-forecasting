# NARX Time Series Forecasting

Machine learning project for the course **INFO-F-422 Statistical Foundations of Machine Learning** (ULB, 2025–2026), team project.

The goal is to learn nonlinear dynamic systems of the NARX type (Nonlinear AutoRegressive with eXogenous inputs) from data, and to predict their outputs recursively over many steps.

## What the notebook covers

1. **Simulation** of two reference systems (NARX1, nonlinear with sine terms, and NARX2, rational and weakly excited).
2. **Structure selection**: choosing the delay `d` and the lags `n_a` and `n_b` with a K-fold cross-validated grid search, cross-checked with Ridge regression.
3. **Baseline models**: linear regression, Ridge, Random Forest and ensembles, with and without noise injection.
4. **Deep learning**: MLP models in PyTorch, comparison of architectures, dropout and early stopping, and recursive multi-step-ahead prediction.
5. **Final model** for the provided dataset: an MLP (512 → 256, one model per output) selected by recursive validation.

## Result

The final model reached an **NMSE of 0.0375** on the course leaderboard.

## Files

| File | Content |
| --- | --- |
| `Proj_ML.ipynb` | Full analysis, models and results |
| `StudentdataNARX.npz` | Dataset provided for the project |
| `submission.npz` | Final predictions submitted |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook Proj_ML.ipynb
```

## Team

Team project carried out at ULB by Ethan Rogge and fellow students.
