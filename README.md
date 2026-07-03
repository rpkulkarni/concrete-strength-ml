# Machine Learning-Based Prediction of Concrete Compressive Strength

Reproducible code accompanying the journal article:

> **Machine Learning-Based Prediction of Concrete Compressive Strength: A Comparative Study of Ensemble and Gradient-Boosting Algorithms with Hyperparameter Optimisation**
> Humera Khanum, Department of Civil Engineering, Symbiosis Institute of Technology (SIT), Pune, India

## Overview

This repository contains a single end-to-end pipeline (`concrete_strength_ml.py`) that:

1. Loads and cleans the UCI Concrete Compressive Strength dataset (duplicate removal)
2. Performs exploratory data analysis (descriptive statistics, correlation heatmap, distribution and scatter plots)
3. Trains and compares 8 regression models: Linear Regression, Ridge Regression, Support Vector Regression (RBF), Random Forest, Extra Trees, Gradient Boosting, an MLP neural network, and XGBoost
4. Evaluates every model with an 80:20 train/test split **and** 10-fold cross-validation
5. Runs randomised hyperparameter search on the best-performing model (XGBoost)
6. Produces feature-importance analysis and diagnostic plots (predicted-vs-actual, residuals, model comparison)

## Dataset

UCI Machine Learning Repository — Concrete Compressive Strength
Source: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength

> Yeh, I. (1998). *Concrete Compressive Strength* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67

Download `Concrete_Data.xls` from the link above and place it in the repo root (or pass its path via `--input`).

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python concrete_strength_ml.py --input Concrete_Data.xls --outdir results
```

Optional arguments:

| Flag | Default | Description |
|---|---|---|
| `--input` | `Concrete_Data.xls` | Path to the raw dataset (`.xls`, `.xlsx`, or `.csv`) |
| `--outdir` | `results` | Output directory for all generated files |
| `--search-iters` | `40` | Number of iterations for the randomised hyperparameter search |

## Output

Running the script populates `--outdir` with:

```
results/
├── concrete_clean.csv              # de-duplicated dataset
├── descriptive_statistics.csv      # summary statistics table
├── model_comparison_summary.csv    # metrics for all 8 baseline models
├── model_comparison_full.csv       # baseline + tuned XGBoost metrics
├── feature_importance.csv          # XGBoost gain-based feature importance
├── best_model_metrics.json         # tuned model hyperparameters + metrics
└── figures/
    ├── fig1_correlation.png
    ├── fig2_strength_dist.png
    ├── fig3_scatter_grid.png
    ├── fig4_model_comparison.png
    ├── fig5_feature_importance.png
    ├── fig6_pred_vs_actual.png
    └── fig7_residuals.png
```

## Headline results

| Model | Test R² | Test RMSE (MPa) |
|---|---|---|
| Linear / Ridge Regression | 0.58 | 11.19 |
| Support Vector Regression (RBF) | 0.88 | 6.04 |
| Random Forest | 0.91 | 5.13 |
| Extra Trees | 0.92 | 4.78 |
| Gradient Boosting | 0.94 | 4.31 |
| **XGBoost (tuned)** | **0.94** | **4.12** |

Top predictors by XGBoost feature importance: **Age > Cement > Water > Superplasticizer**.

## License

MIT License (code). The dataset itself is subject to the UCI Machine Learning Repository's terms and the citation requirements of Prof. I-Cheng Yeh's original publication.

## Citation

If you use this code, please cite the original dataset:

```
Yeh, I.-C. (1998). Modeling of strength of high-performance concrete using
artificial neural networks. Cement and Concrete Research, 28(12), 1797–1808.
```
