"""
concrete_strength_ml.py

Machine Learning-Based Prediction of Concrete Compressive Strength
--------------------------------------------------------------------
Reproducible pipeline accompanying the journal article:

    "Machine Learning-Based Prediction of Concrete Compressive Strength:
    A Comparative Study of Ensemble and Gradient-Boosting Algorithms with
    Hyperparameter Optimisation"

    Humera Khanum, Department of Civil Engineering,
    Symbiosis Institute of Technology (SIT), Pune, India

This script performs the complete analysis pipeline used in the article:
    1. Data loading and cleaning (duplicate removal)
    2. Exploratory data analysis (descriptive statistics, correlation,
       distribution, and scatter plots)
    3. Training and comparison of 8 regression models:
         - Linear Regression
         - Ridge Regression
         - Support Vector Regression (RBF kernel)
         - Random Forest
         - Extra Trees
         - Gradient Boosting
         - Multilayer Perceptron (MLP) Neural Network
         - XGBoost
    4. 10-fold cross-validation for every model
    5. Randomised hyperparameter search for the best model (XGBoost)
    6. Feature importance analysis
    7. Diagnostic plots: predicted vs. actual, residuals, model comparison

Dataset
-------
UCI Machine Learning Repository: Concrete Compressive Strength
Source: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength
Citation: Yeh, I. (1998). Concrete Compressive Strength [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67

Usage
-----
    python concrete_strength_ml.py --input Concrete_Data.xls --outdir results

Requirements
------------
    pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, xlrd, openpyxl

Author: Humera Khanum (SIT Pune) | Pipeline generated with Claude (Anthropic)
License: MIT
"""

import argparse
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Standardised, human-readable column names used throughout this script.
COLUMN_NAMES = [
    "Cement",
    "BlastFurnaceSlag",
    "FlyAsh",
    "Water",
    "Superplasticizer",
    "CoarseAggregate",
    "FineAggregate",
    "Age",
    "Strength",
]


# --------------------------------------------------------------------------- #
# 1. Data loading and cleaning
# --------------------------------------------------------------------------- #
def load_and_clean_data(input_path: str) -> pd.DataFrame:
    """
    Load the raw Concrete Compressive Strength dataset (.xls/.xlsx/.csv),
    rename columns to short, consistent names, and remove exact-duplicate
    records.

    Parameters
    ----------
    input_path : str
        Path to the raw dataset file (Concrete_Data.xls or equivalent).

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe with columns defined in COLUMN_NAMES.
    """
    ext = os.path.splitext(input_path)[1].lower()
    if ext in (".xls", ".xlsx"):
        df = pd.read_excel(input_path)
    elif ext == ".csv":
        df = pd.read_csv(input_path)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")

    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(
            f"Expected {len(COLUMN_NAMES)} columns, found {df.shape[1]}. "
            "Check that the input file matches the UCI Concrete dataset schema."
        )
    df.columns = COLUMN_NAMES

    n_missing = df.isnull().sum().sum()
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_after = len(df)

    print(f"Loaded {n_before} records ({n_missing} missing values found).")
    print(f"Removed {n_before - n_after} exact-duplicate records "
          f"-> {n_after} unique records remain.")

    return df


# --------------------------------------------------------------------------- #
# 2. Exploratory data analysis
# --------------------------------------------------------------------------- #
def run_eda(df: pd.DataFrame, outdir: str) -> None:
    """
    Generate descriptive statistics and exploratory plots:
      - Table of summary statistics (CSV)
      - Correlation heatmap
      - Target (strength) distribution histogram
      - Grid of bivariate scatter plots (each feature vs. strength)
    """
    figs_dir = os.path.join(outdir, "figures")
    os.makedirs(figs_dir, exist_ok=True)

    plt.rcParams.update({"font.size": 11, "figure.dpi": 150})

    # Descriptive statistics
    desc = df.describe().T
    desc.to_csv(os.path.join(outdir, "descriptive_statistics.csv"))
    print("\nDescriptive statistics:\n", desc.round(2))

    # Correlation matrix
    plt.figure(figsize=(8, 6.5))
    corr = df.corr()
    sns.heatmap(
        corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
        square=True, cbar_kws={"label": "Pearson r"},
    )
    plt.title("Correlation Matrix of Concrete Mix Variables")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "fig1_correlation.png"))
    plt.close()

    # Target distribution
    plt.figure(figsize=(6, 4.5))
    sns.histplot(df["Strength"], kde=True, color="steelblue")
    plt.xlabel("Compressive Strength (MPa)")
    plt.ylabel("Frequency")
    plt.title("Distribution of Concrete Compressive Strength")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "fig2_strength_dist.png"))
    plt.close()

    # Bivariate scatter grid
    feature_cols = [c for c in df.columns if c != "Strength"]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, feat in zip(axes.flat, feature_cols):
        ax.scatter(df[feat], df["Strength"], s=8, alpha=0.4, color="teal")
        ax.set_xlabel(feat)
        ax.set_ylabel("Strength (MPa)")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "fig3_scatter_grid.png"))
    plt.close()

    print("\nCorrelation with target (Strength), sorted:\n",
          corr["Strength"].sort_values(ascending=False))


# --------------------------------------------------------------------------- #
# 3. Model definitions
# --------------------------------------------------------------------------- #
def get_candidate_models() -> dict:
    """
    Return a dictionary of the 8 candidate regression models evaluated in
    the study, along with a flag indicating whether each requires
    standardised (scaled) input features.

    Returns
    -------
    dict[str, dict]
        Mapping of model name -> {"model": estimator, "scaled": bool}
    """
    return {
        "Linear Regression": {
            "model": LinearRegression(),
            "scaled": True,
        },
        "Ridge Regression": {
            "model": Ridge(alpha=1.0),
            "scaled": True,
        },
        "Support Vector Regression (RBF)": {
            "model": SVR(kernel="rbf", C=100, gamma="scale", epsilon=0.5),
            "scaled": True,
        },
        "Random Forest": {
            "model": RandomForestRegressor(
                n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1
            ),
            "scaled": False,
        },
        "Extra Trees": {
            "model": ExtraTreesRegressor(
                n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1
            ),
            "scaled": False,
        },
        "Gradient Boosting": {
            "model": GradientBoostingRegressor(
                n_estimators=500, learning_rate=0.05, max_depth=4,
                random_state=RANDOM_STATE,
            ),
            "scaled": False,
        },
        "MLP Neural Network": {
            "model": MLPRegressor(
                hidden_layer_sizes=(64, 32), activation="relu",
                solver="adam", max_iter=3000, random_state=RANDOM_STATE,
                early_stopping=True,
            ),
            "scaled": True,
        },
        "XGBoost": {
            "model": xgb.XGBRegressor(
                n_estimators=600, learning_rate=0.03, max_depth=5,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                random_state=RANDOM_STATE, n_jobs=-1,
            ),
            "scaled": False,
        },
    }


# --------------------------------------------------------------------------- #
# 4. Model training and comparison
# --------------------------------------------------------------------------- #
def evaluate_model(name, model, X_train, X_test, y_train, y_test,
                    X_train_scaled, X_test_scaled, scaled, kfold):
    """
    Fit a model, evaluate it on the hold-out test set, and compute
    10-fold cross-validated R^2 on the training set.

    Returns
    -------
    dict
        Dictionary of evaluation metrics and the fitted model/predictions.
    """
    Xtr = X_train_scaled if scaled else X_train
    Xte = X_test_scaled if scaled else X_test

    model.fit(Xtr, y_train)
    pred = model.predict(Xte)

    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    cv_scores = cross_val_score(model, Xtr, y_train, cv=kfold, scoring="r2")

    return {
        "name": name,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "CV_R2_mean": cv_scores.mean(),
        "CV_R2_std": cv_scores.std(),
        "model": model,
        "pred": pred,
    }


def compare_models(df: pd.DataFrame, outdir: str, test_size: float = 0.2):
    """
    Train and compare all candidate models using an 80:20 train-test split
    and 10-fold cross-validation. Saves a summary CSV of results.

    Returns
    -------
    tuple
        (summary_df, results_list, split_data_dict)
    """
    X = df.drop(columns=["Strength"])
    y = df["Strength"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    kfold = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    results = []
    for name, spec in get_candidate_models().items():
        res = evaluate_model(
            name, spec["model"], X_train, X_test, y_train, y_test,
            X_train_scaled, X_test_scaled, spec["scaled"], kfold,
        )
        results.append(res)
        print(f"{name:35s} | RMSE={res['RMSE']:.3f}  MAE={res['MAE']:.3f}  "
              f"R2={res['R2']:.4f}  CV_R2={res['CV_R2_mean']:.4f}"
              f"+/-{res['CV_R2_std']:.4f}")

    summary = pd.DataFrame(
        [{k: v[k] for k in ["name", "RMSE", "MAE", "R2", "CV_R2_mean", "CV_R2_std"]}
         for v in results]
    ).sort_values("R2", ascending=False).reset_index(drop=True)

    summary.to_csv(os.path.join(outdir, "model_comparison_summary.csv"), index=False)

    split_data = {
        "X": X, "y": y,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "kfold": kfold,
    }
    return summary, results, split_data


# --------------------------------------------------------------------------- #
# 5. Hyperparameter tuning of the best model (XGBoost)
# --------------------------------------------------------------------------- #
def tune_xgboost(split_data: dict, outdir: str, n_iter: int = 40):
    """
    Perform randomised hyperparameter search (10-fold CV) for XGBoost,
    the best-performing baseline model, and evaluate the tuned model on
    the hold-out test set.

    Returns
    -------
    tuple
        (best_estimator, metrics_dict, predictions)
    """
    X_train, X_test = split_data["X_train"], split_data["X_test"]
    y_train, y_test = split_data["y_train"], split_data["y_test"]
    kfold = split_data["kfold"]

    param_grid = {
        "n_estimators": [400, 600, 800],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
    }

    search = RandomizedSearchCV(
        xgb.XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1),
        param_grid, n_iter=n_iter, cv=kfold, scoring="r2",
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    pred = best_model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=kfold, scoring="r2")

    metrics = {
        "best_params": search.best_params_,
        "test_RMSE": rmse,
        "test_MAE": mae,
        "test_R2": r2,
        "cv_R2_mean": cv_scores.mean(),
        "cv_R2_std": cv_scores.std(),
    }

    print("\nBest XGBoost hyperparameters:", search.best_params_)
    print(f"Tuned XGBoost -> RMSE={rmse:.3f}  MAE={mae:.3f}  R2={r2:.4f}  "
          f"CV_R2={cv_scores.mean():.4f}+/-{cv_scores.std():.4f}")

    with open(os.path.join(outdir, "best_model_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return best_model, metrics, pred


# --------------------------------------------------------------------------- #
# 6. Feature importance and diagnostic plots
# --------------------------------------------------------------------------- #
def analyse_and_plot_results(best_model, split_data, pred, metrics, outdir):
    """
    Generate the feature-importance plot, predicted-vs-actual plot,
    residual plot, and save the feature importance table.
    """
    figs_dir = os.path.join(outdir, "figures")
    os.makedirs(figs_dir, exist_ok=True)

    X, y_test = split_data["X"], split_data["y_test"]

    # Feature importance
    importances = best_model.feature_importances_
    feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)
    feat_imp.to_csv(os.path.join(outdir, "feature_importance.csv"))
    print("\nFeature importance (gain, tuned XGBoost):\n", feat_imp)

    plt.figure(figsize=(7, 5))
    feat_imp.sort_values().plot(kind="barh", color="darkorange")
    plt.xlabel("Relative Importance (Gain)")
    plt.title("XGBoost Feature Importance for Compressive Strength Prediction")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "fig5_feature_importance.png"))
    plt.close()

    # Predicted vs actual
    r2, rmse = metrics["test_R2"], metrics["test_RMSE"]
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, pred, alpha=0.5, color="crimson", s=20)
    lims = [min(y_test.min(), pred.min()) - 2, max(y_test.max(), pred.max()) + 2]
    plt.plot(lims, lims, "k--", lw=1.5, label="Ideal (y=x)")
    plt.xlabel("Actual Compressive Strength (MPa)")
    plt.ylabel("Predicted Compressive Strength (MPa)")
    plt.title(f"Tuned XGBoost: Predicted vs Actual (Test Set)\n"
              f"R\u00b2 = {r2:.3f}, RMSE = {rmse:.2f} MPa")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "fig6_pred_vs_actual.png"))
    plt.close()

    # Residuals
    resid = y_test.values - pred
    plt.figure(figsize=(6, 4.5))
    plt.scatter(pred, resid, alpha=0.5, color="seagreen", s=20)
    plt.axhline(0, color="k", linestyle="--")
    plt.xlabel("Predicted Strength (MPa)")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residual Plot - Tuned XGBoost Model")
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "fig7_residuals.png"))
    plt.close()

    return feat_imp


def plot_model_comparison(summary: pd.DataFrame, tuned_metrics: dict, outdir: str):
    """
    Bar chart comparing test-set R^2 across all baseline models plus the
    tuned XGBoost model.
    """
    figs_dir = os.path.join(outdir, "figures")
    os.makedirs(figs_dir, exist_ok=True)

    tuned_row = pd.DataFrame([{
        "name": "XGBoost (Tuned)",
        "RMSE": tuned_metrics["test_RMSE"],
        "MAE": tuned_metrics["test_MAE"],
        "R2": tuned_metrics["test_R2"],
        "CV_R2_mean": tuned_metrics["cv_R2_mean"],
        "CV_R2_std": tuned_metrics["cv_R2_std"],
    }])
    full = pd.concat([summary, tuned_row], ignore_index=True).sort_values("R2")
    full.to_csv(os.path.join(outdir, "model_comparison_full.csv"), index=False)

    colors = ["darkorange" if "Tuned" in n else "steelblue" for n in full["name"]]
    plt.figure(figsize=(8, 5))
    plt.barh(full["name"], full["R2"], color=colors)
    plt.xlabel("Test R\u00b2")
    plt.title("Model Comparison: Test Set R\u00b2")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(figs_dir, "fig4_model_comparison.png"))
    plt.close()

    return full


# --------------------------------------------------------------------------- #
# 7. Main pipeline
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(
        description="ML pipeline for concrete compressive strength prediction."
    )
    parser.add_argument(
        "--input", type=str, default="Concrete_Data.xls",
        help="Path to the raw UCI Concrete Compressive Strength dataset "
             "(.xls/.xlsx/.csv).",
    )
    parser.add_argument(
        "--outdir", type=str, default="results",
        help="Directory where results (CSVs, figures, JSON) will be saved.",
    )
    parser.add_argument(
        "--search-iters", type=int, default=40,
        help="Number of iterations for randomised hyperparameter search.",
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    print("=" * 70)
    print("STEP 1: Loading and cleaning data")
    print("=" * 70)
    df = load_and_clean_data(args.input)
    df.to_csv(os.path.join(args.outdir, "concrete_clean.csv"), index=False)

    print("\n" + "=" * 70)
    print("STEP 2: Exploratory data analysis")
    print("=" * 70)
    run_eda(df, args.outdir)

    print("\n" + "=" * 70)
    print("STEP 3: Training and comparing 8 candidate models "
          "(80:20 split + 10-fold CV)")
    print("=" * 70)
    summary, results, split_data = compare_models(df, args.outdir)
    print("\nModel comparison summary (sorted by test R2):\n", summary)

    print("\n" + "=" * 70)
    print("STEP 4: Hyperparameter tuning of the best model (XGBoost)")
    print("=" * 70)
    best_model, tuned_metrics, tuned_pred = tune_xgboost(
        split_data, args.outdir, n_iter=args.search_iters
    )

    print("\n" + "=" * 70)
    print("STEP 5: Feature importance and diagnostic plots")
    print("=" * 70)
    analyse_and_plot_results(best_model, split_data, tuned_pred, tuned_metrics, args.outdir)
    plot_model_comparison(summary, tuned_metrics, args.outdir)

    print("\nPipeline complete. Results saved to:", os.path.abspath(args.outdir))


if __name__ == "__main__":
    main()
