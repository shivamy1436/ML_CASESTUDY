"""
train_model.py
==============
Step 2 of the project: train the Ridge Regression pipeline.

What this script does
    1. loads data/solar_rooftops.csv  (creates it first if it is missing)
    2. splits the data 80 % train / 20 % test (random_state = 42)
    3. tunes Ridge alpha (and polynomial degree) with 5-fold cross-validation
    4. evaluates on the untouched test set: RMSE, MAE, R2
    5. runs a feature sensitivity analysis
    6. saves:  models/solar_ridge_pipeline.pkl
               models/evaluation_metrics.json
               reports/figures/*.png   (charts used in the report)

Run:   python train_model.py
"""

import platform
import sys

import matplotlib
import numpy as np
import pandas as pd
import sklearn

from generate_dataset import CSV_PATH
from src import visualization as viz
from src.model import (
    CV_FOLDS, DEGREE_GRID, MODEL_PATH, METRICS_PATH, PROJECT_ROOT, RANDOM_STATE, TEST_SIZE,
    baseline_from_data, cv_results_table, evaluate, load_data, permutation_importance_table,
    predict_frame, save_metrics, save_pipeline, sensitivity_table, simulation_rule_predictor,
    split_data, tune_with_cross_validation,
)
from src.simulation import FEATURE_COLUMNS, SEED, TRAINING_RANGES, generate_dataset, seasonal_profile

FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def main():
    # 1. Data ----------------------------------------------------------------
    if not CSV_PATH.exists():
        print("CSV not found - creating it first ...")
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate_dataset().to_csv(CSV_PATH, index=False)
    df = load_data(CSV_PATH)
    print(f"Loaded {len(df)} rows from {CSV_PATH}")

    # 2. Split ---------------------------------------------------------------
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"Training rows: {len(X_train)}   Test rows: {len(X_test)}")

    # 3. Cross-validation (training data only -> no leakage) -----------------
    print("\nTuning Ridge with 5-fold cross-validation ...")
    grid = tune_with_cross_validation(X_train, y_train)
    best_degree = int(grid.best_params_["poly__degree"])
    best_alpha = float(grid.best_params_["ridge__alpha"])
    print(f"Best polynomial degree: {best_degree}")
    print(f"Best alpha            : {best_alpha:.4g}")
    print(f"Best CV RMSE          : {-grid.best_score_:.1f} kWh/year")
    model = grid.best_estimator_

    # Baseline: plain straight-line Ridge (degree 1) for comparison
    base_grid = tune_with_cross_validation(X_train, y_train, degrees=[1])
    base_test = evaluate(base_grid.best_estimator_, X_test, y_test)

    # 4. Evaluation ----------------------------------------------------------
    train_metrics = evaluate(model, X_train, y_train)
    test_metrics = evaluate(model, X_test, y_test)
    print("\nTest-set results (data the model never saw):")
    print(f"  RMSE: {test_metrics['rmse_kwh']:.1f} kWh/year")
    print(f"  MAE : {test_metrics['mae_kwh']:.1f} kWh/year")
    print(f"  R2  : {test_metrics['r2']:.4f}")
    print(f"Baseline straight-line Ridge test R2: {base_test['r2']:.4f}")

    y_pred = np.clip(model.predict(X_test), 0, None)
    residuals = y_test.to_numpy() - y_pred

    # 5. Sensitivity analysis -----------------------------------------------
    baseline = baseline_from_data(df)
    sens_model, base_pred_model = sensitivity_table(lambda f: predict_frame(model, f), baseline)
    sens_rule, base_pred_rule = sensitivity_table(simulation_rule_predictor, baseline)
    perm = permutation_importance_table(model, X_test, y_test)
    print("\nSensitivity (model): % change over training range")
    print(sens_model[["feature", "range_effect_pct", "step", "step_change_pct"]].round(2).to_string(index=False))

    # 6. Save everything -----------------------------------------------------
    save_pipeline(model, MODEL_PATH)

    cv_table = cv_results_table(grid)
    metrics = {
        "project": "Rooftop Solar Yield Estimator (Case Study 122)",
        "seed": SEED,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "degree_grid": DEGREE_GRID,
        "n_samples": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "best_params": {"degree": best_degree, "alpha": best_alpha},
        "best_cv_rmse_kwh": float(-grid.best_score_),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "baseline_linear_ridge": {
            "best_alpha": float(base_grid.best_params_["ridge__alpha"]),
            "best_cv_rmse_kwh": float(-base_grid.best_score_),
            "test_metrics": base_test,
        },
        "residuals": {"mean_kwh": float(residuals.mean()), "std_kwh": float(residuals.std(ddof=1))},
        "target_summary": {"mean_kwh": float(df["annual_generation_kwh"].mean()),
                           "min_kwh": float(df["annual_generation_kwh"].min()),
                           "max_kwh": float(df["annual_generation_kwh"].max())},
        "training_ranges": {k: list(v) for k, v in TRAINING_RANGES.items()},
        "baseline_rooftop": baseline,
        "baseline_prediction_kwh": base_pred_model,
        "baseline_rule_kwh": base_pred_rule,
        "sensitivity_model": sens_model.to_dict(orient="records"),
        "sensitivity_simulation_rule": sens_rule.to_dict(orient="records"),
        "permutation_importance": perm.to_dict(orient="records"),
        "cv_results_best_degree": cv_table[cv_table["degree"] == best_degree].to_dict(orient="records"),
        "cv_results_degree_1": cv_table[cv_table["degree"] == 1].to_dict(orient="records"),
        "library_versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
        },
    }
    save_metrics(metrics, METRICS_PATH)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    viz.plot_actual_vs_predicted(y_test, y_pred).savefig(FIG_DIR / "actual_vs_predicted.png", dpi=150)
    viz.plot_residuals(y_pred, residuals).savefig(FIG_DIR / "residuals.png", dpi=150)
    viz.plot_sensitivity_bars(sens_model).savefig(FIG_DIR / "sensitivity.png", dpi=150)
    viz.plot_seasonal_profile(seasonal_profile()).savefig(FIG_DIR / "seasonal_profile.png", dpi=150)

    print(f"\nSaved model   : {MODEL_PATH}")
    print(f"Saved metrics : {METRICS_PATH}")
    print(f"Saved figures : {FIG_DIR}")
    print(f"Python {sys.version.split()[0]} | scikit-learn {sklearn.__version__}")


if __name__ == "__main__":
    main()
