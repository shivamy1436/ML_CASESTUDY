"""
model.py
========
Everything about the machine-learning model lives here:

    load data -> split 80:20 -> build Ridge pipeline -> tune alpha with
    cross-validation -> evaluate -> save / load -> predict -> sensitivity analysis

The same functions are used by train_model.py, the notebook, the tests and
the Streamlit app, so the whole project stays consistent.
"""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.simulation import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    TRAINING_RANGES,
    annual_generation_clean,
    generate_dataset,
)

# ----------------------------------------------------------------------
# Settings and file locations
# ----------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "solar_rooftops.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "solar_ridge_pipeline.pkl"
METRICS_PATH = PROJECT_ROOT / "models" / "evaluation_metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.20                       # 80 : 20 split
CV_FOLDS = 5                           # 5-fold cross-validation
ALPHA_GRID = np.logspace(-3, 3, 13)    # 0.001 ... 1000 (candidate regularisation strengths)
DEGREE_GRID = [1, 2, 3]                # 1 = straight-line model, 2-3 = adds curves & interactions

# Allowed values for a prediction request (input validation)
VALID_LIMITS = {
    "panel_area_m2": (1.0, 1000.0),
    "tilt_angle_deg": (0.0, 90.0),
    "avg_irradiance_kwh_m2_day": (0.5, 12.0),
    "shading_pct": (0.0, 100.0),
}


# ----------------------------------------------------------------------
# Data loading and splitting
# ----------------------------------------------------------------------
def load_data(path=DATA_PATH):
    """Read the CSV created by generate_dataset.py."""
    return pd.read_csv(path)


def split_data(df):
    """
    80 % training / 20 % testing split with random_state = 42.
    The test set is locked away: it is only used for the final evaluation.
    """
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)


# ----------------------------------------------------------------------
# Pipeline and cross-validation
# ----------------------------------------------------------------------
def build_pipeline(degree=1, alpha=1.0):
    """
    Pipeline = a chain of steps that is fitted ONLY on training data.
      1. poly   : (optional) creates curved / interaction features such as
                  area x irradiance.  degree=1 leaves the features unchanged.
      2. scaler : StandardScaler -> every feature gets mean 0 and spread 1,
                  so Ridge penalises all features fairly.
      3. ridge  : Ridge Regression with regularisation strength `alpha`.
    Because everything is inside one Pipeline, cross-validation re-fits the
    scaler inside every fold -> no data leakage.
    """
    return Pipeline([
        ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])


def tune_with_cross_validation(X_train, y_train, degrees=None, alphas=None, cv=CV_FOLDS):
    """
    GridSearchCV tries every (degree, alpha) pair with 5-fold cross-validation
    on the TRAINING data only and keeps the pair with the lowest RMSE.
    The best pipeline is automatically re-fitted on the whole training set.
    """
    degrees = DEGREE_GRID if degrees is None else degrees
    alphas = ALPHA_GRID if alphas is None else alphas
    grid = GridSearchCV(
        estimator=build_pipeline(),
        param_grid={"poly__degree": list(degrees), "ridge__alpha": list(alphas)},
        scoring="neg_root_mean_squared_error",   # sklearn maximises, so RMSE is negated
        cv=cv,
        refit=True,
    )
    grid.fit(X_train, y_train)
    return grid


def cv_results_table(grid):
    """Tidy table of the cross-validation results (one row per degree/alpha pair)."""
    res = pd.DataFrame(grid.cv_results_)
    table = pd.DataFrame({
        "degree": res["param_poly__degree"].astype(int),
        "alpha": res["param_ridge__alpha"].astype(float),
        "cv_rmse": -res["mean_test_score"],
        "cv_rmse_std": res["std_test_score"],
    })
    return table.sort_values(["degree", "alpha"]).reset_index(drop=True)


def evaluate(model, X, y):
    """RMSE (kWh), MAE (kWh) and R2 of a fitted model on the data (X, y)."""
    pred = np.clip(model.predict(X), 0.0, None)   # a yearly yield cannot be negative
    rmse = math.sqrt(mean_squared_error(y, pred))
    return {
        "rmse_kwh": float(rmse),
        "mae_kwh": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
    }


# ----------------------------------------------------------------------
# Saving and loading
# ----------------------------------------------------------------------
def save_pipeline(pipeline, path=MODEL_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load_pipeline(path=MODEL_PATH):
    return joblib.load(path)


def save_metrics(metrics, path=METRICS_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def load_metrics(path=METRICS_PATH):
    """Return the saved metrics dictionary, or None if the file does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_or_train_pipeline(model_path=MODEL_PATH, data_path=DATA_PATH):
    """
    Used by the Streamlit app.  Normally just loads the saved model.
    If the file is missing or was saved by an incompatible scikit-learn
    version, the model is re-trained from the CSV (a few seconds).
    """
    try:
        return load_pipeline(model_path)
    except Exception:
        if Path(data_path).exists():
            df = load_data(data_path)
        else:
            df = generate_dataset()
        X_train, _, y_train, _ = split_data(df)
        grid = tune_with_cross_validation(X_train, y_train)
        save_pipeline(grid.best_estimator_, model_path)
        return grid.best_estimator_


# ----------------------------------------------------------------------
# Input validation and prediction
# ----------------------------------------------------------------------
def validate_inputs(area_m2, tilt_deg, irradiance, shading_pct):
    """
    Check that the four inputs are real numbers inside sensible limits.
    Returns them as floats, or raises ValueError with a clear message.
    """
    values = {
        "panel_area_m2": area_m2,
        "tilt_angle_deg": tilt_deg,
        "avg_irradiance_kwh_m2_day": irradiance,
        "shading_pct": shading_pct,
    }
    clean = {}
    for name, value in values.items():
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number, got {value!r}")
        if math.isnan(number) or math.isinf(number):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
        low, high = VALID_LIMITS[name]
        if not (low <= number <= high):
            raise ValueError(f"{name} must be between {low} and {high}, got {number}")
        clean[name] = number
    return clean


def predict_annual_generation(pipeline, area_m2, tilt_deg, irradiance, shading_pct):
    """Predict yearly generation (kWh) for ONE rooftop.  Never returns a negative value."""
    v = validate_inputs(area_m2, tilt_deg, irradiance, shading_pct)
    row = pd.DataFrame([v], columns=FEATURE_COLUMNS)   # same column names as in training
    prediction = float(pipeline.predict(row)[0])
    return max(prediction, 0.0)


def predict_frame(pipeline, frame):
    """Predict for many rooftops at once (a DataFrame with the four feature columns)."""
    return np.clip(pipeline.predict(frame[FEATURE_COLUMNS]), 0.0, None)


# ----------------------------------------------------------------------
# Training-range warning logic
# ----------------------------------------------------------------------
def is_outside_range(value, low, high):
    """True if value is smaller than low or larger than high."""
    return value < low or value > high


def tilt_out_of_range(tilt_deg, ranges=None):
    """True when the roof tilt lies outside the tilt range the model was trained on."""
    low, high = (ranges or TRAINING_RANGES)["tilt_angle_deg"]
    return is_outside_range(tilt_deg, low, high)


def tilt_warning_message(tilt_deg, ranges=None):
    """Text shown in st.warning(); returns None when the tilt is inside the range."""
    low, high = (ranges or TRAINING_RANGES)["tilt_angle_deg"]
    if not is_outside_range(tilt_deg, low, high):
        return None
    return (
        f"Roof tilt {tilt_deg:g}° is outside the range the model was trained on "
        f"({low:g}°–{high:g}°). The model has seen no examples there and is "
        "extrapolating, so this prediction may be less reliable."
    )


NICE_NAMES = {
    "panel_area_m2": "Panel area",
    "tilt_angle_deg": "Roof tilt",
    "avg_irradiance_kwh_m2_day": "Solar irradiance",
    "shading_pct": "Shading",
}


def other_range_messages(area_m2, irradiance, shading_pct, ranges=None):
    """Same idea for the other three inputs (shown as extra notes in the app)."""
    ranges = ranges or TRAINING_RANGES
    checks = {
        "panel_area_m2": area_m2,
        "avg_irradiance_kwh_m2_day": irradiance,
        "shading_pct": shading_pct,
    }
    messages = []
    for name, value in checks.items():
        low, high = ranges[name]
        if is_outside_range(value, low, high):
            messages.append(
                f"{NICE_NAMES[name]} {value:g} is outside the training range ({low:g}–{high:g})."
            )
    return messages


# ----------------------------------------------------------------------
# Feature sensitivity analysis
# ----------------------------------------------------------------------
SENSITIVITY_STEPS = {            # a "natural" step for each feature
    "panel_area_m2": 10.0,                  # +10 m2
    "tilt_angle_deg": 10.0,                 # +10 degrees
    "avg_irradiance_kwh_m2_day": 1.0,       # +1 kWh/m2/day
    "shading_pct": 10.0,                    # +10 percentage points
}
STEP_UNITS = {
    "panel_area_m2": "+10 m²",
    "tilt_angle_deg": "+10°",
    "avg_irradiance_kwh_m2_day": "+1 kWh/m²/day",
    "shading_pct": "+10 % points",
}


def baseline_from_data(df):
    """Typical rooftop = the median of every feature."""
    return {c: float(df[c].median()) for c in FEATURE_COLUMNS}


def sensitivity_table(predict_fn, baseline, ranges=None, n_points=50):
    """
    One-at-a-time sensitivity analysis.
    `predict_fn` takes a DataFrame (four feature columns) and returns kWh/year.

    For each feature we keep the other three at their baseline (median) values and
      (a) sweep the feature over its whole training range -> 'range effect'
          = highest minus lowest predicted yield, as % of the baseline yield;
      (b) change it by one natural step (e.g. +10 % points shading) -> 'step effect'.
    """
    ranges = ranges or TRAINING_RANGES
    base_row = pd.DataFrame([baseline], columns=FEATURE_COLUMNS)
    base_pred = float(predict_fn(base_row)[0])

    rows = []
    for feature in FEATURE_COLUMNS:
        low, high = ranges[feature]
        sweep = pd.DataFrame([baseline] * n_points, columns=FEATURE_COLUMNS)
        sweep[feature] = np.linspace(low, high, n_points)
        preds = np.asarray(predict_fn(sweep), dtype=float)
        range_effect_kwh = float(preds.max() - preds.min())

        stepped = dict(baseline)
        stepped[feature] = baseline[feature] + SENSITIVITY_STEPS[feature]
        step_pred = float(predict_fn(pd.DataFrame([stepped], columns=FEATURE_COLUMNS))[0])
        step_change_kwh = step_pred - base_pred

        rows.append({
            "feature": feature,
            "range_low": float(low),
            "range_high": float(high),
            "range_effect_kwh": range_effect_kwh,
            "range_effect_pct": 100.0 * range_effect_kwh / base_pred,
            "step": STEP_UNITS[feature],
            "step_change_kwh": step_change_kwh,
            "step_change_pct": 100.0 * step_change_kwh / base_pred,
        })
    return pd.DataFrame(rows), base_pred


def simulation_rule_predictor(frame):
    """The noise-free rule of the simulated world (used to compare with the model)."""
    return annual_generation_clean(
        frame["panel_area_m2"].to_numpy(),
        frame["tilt_angle_deg"].to_numpy(),
        frame["avg_irradiance_kwh_m2_day"].to_numpy(),
        frame["shading_pct"].to_numpy(),
    )


def permutation_importance_table(pipeline, X_test, y_test, n_repeats=20):
    """
    Permutation importance: shuffle ONE feature in the test set and see how much the
    RMSE gets worse.  Bigger increase = the model relies more on that feature.
    """
    result = permutation_importance(
        pipeline, X_test, y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=n_repeats, random_state=RANDOM_STATE,
    )
    table = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "rmse_increase_kwh": result.importances_mean,
        "std": result.importances_std,
    })
    return table.sort_values("rmse_increase_kwh", ascending=False).reset_index(drop=True)
