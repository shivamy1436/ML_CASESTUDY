"""
Automated tests for the Rooftop Solar Yield Estimator.

Run from the project folder with:   pytest -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Make "src" importable no matter where pytest is started from
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import calculator as calc          # noqa: E402
from src import model as mdl                # noqa: E402
from src import simulation as sim           # noqa: E402
from src import ui                          # noqa: E402

# One small helper dataset shared by several tests (generated once)
DF = sim.generate_dataset()


# ----------------------------------------------------------------------
# 1. Dataset generation
# ----------------------------------------------------------------------
def test_dataset_has_700_rows_and_correct_columns():
    assert len(DF) == 700
    assert list(DF.columns) == sim.FEATURE_COLUMNS + [sim.TARGET_COLUMN]


def test_dataset_is_reproducible_with_seed_42():
    again = sim.generate_dataset(n_samples=700, seed=42)
    pd.testing.assert_frame_equal(DF, again)
    different = sim.generate_dataset(n_samples=700, seed=7)
    assert not DF.equals(different)


def test_dataset_values_are_physically_sensible():
    assert not DF.isna().any().any()
    assert (DF["annual_generation_kwh"] >= 0).all()          # no negative generation
    assert DF["shading_pct"].between(0, 100).all()
    for column, (low, high) in sim.TRAINING_RANGES.items():
        assert DF[column].between(low, high).all(), column


def test_seasonal_profile_averages_to_one_and_has_12_months():
    profile = sim.seasonal_profile()
    assert len(profile) == 12
    assert profile.mean() == pytest.approx(1.0)
    assert profile.min() > 0


def test_saved_csv_matches_the_simulation():
    csv_path = PROJECT_ROOT / "data" / "solar_rooftops.csv"
    assert csv_path.exists(), "Run python generate_dataset.py first"
    saved = pd.read_csv(csv_path)
    pd.testing.assert_frame_equal(saved, DF, check_exact=False, rtol=1e-9)


def test_shading_has_stronger_effect_than_tilt_in_simulation():
    base = dict(area_m2=50, tilt_deg=20, avg_irradiance=5, shading_pct=10)
    base_kwh = sim.annual_generation_clean(**base)[0]

    tilt_effects = [abs(sim.annual_generation_clean(**{**base, "tilt_deg": t})[0] - base_kwh)
                    for t in np.linspace(*sim.TRAINING_RANGES["tilt_angle_deg"], 20)]
    shade_effects = [abs(sim.annual_generation_clean(**{**base, "shading_pct": s})[0] - base_kwh)
                     for s in np.linspace(*sim.TRAINING_RANGES["shading_pct"], 20)]
    assert max(shade_effects) > 5 * max(tilt_effects)


def test_monthly_share_sums_to_one():
    share = sim.monthly_share(20)
    assert len(share) == 12
    assert share.sum() == pytest.approx(1.0)


# ----------------------------------------------------------------------
# 2. Model training
# ----------------------------------------------------------------------
def test_train_test_split_is_80_20():
    X_train, X_test, y_train, y_test = mdl.split_data(DF)
    assert len(X_train) == 560 and len(X_test) == 140
    assert len(y_train) == 560 and len(y_test) == 140


def test_pipeline_contains_scaler_and_ridge():
    pipe = mdl.build_pipeline()
    assert isinstance(pipe.named_steps["scaler"], StandardScaler)
    assert isinstance(pipe.named_steps["ridge"], Ridge)


def test_cross_validation_selects_alpha_and_model_is_accurate():
    X_train, X_test, y_train, y_test = mdl.split_data(DF)
    grid = mdl.tune_with_cross_validation(X_train, y_train)
    assert grid.best_params_["ridge__alpha"] in list(mdl.ALPHA_GRID)
    metrics = mdl.evaluate(grid.best_estimator_, X_test, y_test)
    assert metrics["r2"] > 0.95
    assert metrics["rmse_kwh"] >= metrics["mae_kwh"] > 0


# ----------------------------------------------------------------------
# 3. Model saving / loading / prediction
# ----------------------------------------------------------------------
def test_model_save_and_load_roundtrip(tmp_path):
    X_train, _, y_train, _ = mdl.split_data(DF)
    pipe = mdl.build_pipeline(degree=2, alpha=1.0).fit(X_train, y_train)
    path = tmp_path / "model.pkl"
    mdl.save_pipeline(pipe, path)
    loaded = mdl.load_pipeline(path)
    np.testing.assert_allclose(pipe.predict(X_train), loaded.predict(X_train))


def test_shipped_model_file_loads_and_predicts():
    pipe = mdl.load_pipeline(mdl.MODEL_PATH)
    kwh = mdl.predict_annual_generation(pipe, 40, 20, 5.5, 10)
    assert isinstance(kwh, float)
    assert 3000 < kwh < 15000          # a 40 m2 roof should give a few thousand to ~15000 kWh


def test_predictions_follow_common_sense():
    pipe = mdl.load_pipeline(mdl.MODEL_PATH)
    small = mdl.predict_annual_generation(pipe, 20, 20, 5, 10)
    large = mdl.predict_annual_generation(pipe, 80, 20, 5, 10)
    assert large > small                                     # more panels -> more energy
    sunny = mdl.predict_annual_generation(pipe, 40, 20, 6.5, 10)
    dull = mdl.predict_annual_generation(pipe, 40, 20, 3.5, 10)
    assert sunny > dull                                      # more sun -> more energy
    clear = mdl.predict_annual_generation(pipe, 40, 20, 5, 0)
    shaded = mdl.predict_annual_generation(pipe, 40, 20, 5, 60)
    assert clear > shaded                                    # shading reduces energy


@pytest.mark.parametrize("inputs", [
    (10, 5, 3, 100),      # smallest, dull, fully shaded
    (10, 0, 3, 100),
    (100, 60, 7, 0),
    (55, 45, 5, 50),
])
def test_predictions_are_never_negative(inputs):
    pipe = mdl.load_pipeline(mdl.MODEL_PATH)
    assert mdl.predict_annual_generation(pipe, *inputs) >= 0


def test_saved_metrics_match_a_fresh_evaluation_of_the_saved_model():
    """The numbers in the JSON (and therefore the report) must be the real ones."""
    metrics = mdl.load_metrics()
    assert metrics is not None, "Run python train_model.py first"
    pipe = mdl.load_pipeline(mdl.MODEL_PATH)
    _, X_test, _, y_test = mdl.split_data(mdl.load_data())
    fresh = mdl.evaluate(pipe, X_test, y_test)
    for key in ("rmse_kwh", "mae_kwh", "r2"):
        assert fresh[key] == pytest.approx(metrics["test_metrics"][key], rel=1e-6)


def test_model_sensitivity_shading_larger_than_tilt():
    pipe = mdl.load_pipeline(mdl.MODEL_PATH)
    baseline = mdl.baseline_from_data(DF)
    table, _ = mdl.sensitivity_table(lambda f: mdl.predict_frame(pipe, f), baseline)
    effect = dict(zip(table["feature"], table["range_effect_pct"]))
    assert effect["shading_pct"] > 3 * effect["tilt_angle_deg"]


# ----------------------------------------------------------------------
# 4. Payback calculator
# ----------------------------------------------------------------------
def test_annual_savings_formula():
    assert calc.calculate_annual_savings(10000, 8) == pytest.approx(80000)


def test_payback_formula():
    savings = calc.calculate_annual_savings(10000, 8)          # 80,000
    assert calc.calculate_payback_period(400000, savings) == pytest.approx(5.0)


def test_payback_summary_dictionary():
    result = calc.payback_summary(12000, 7.5, 360000)
    assert result["annual_savings"] == pytest.approx(90000)
    assert result["payback_years"] == pytest.approx(4.0)


def test_zero_savings_is_handled_safely():
    assert calc.calculate_payback_period(300000, 0) is None
    assert calc.calculate_payback_period(300000, calc.calculate_annual_savings(0, 8)) is None
    assert calc.calculate_payback_period(300000, calc.calculate_annual_savings(9000, 0)) is None
    assert calc.format_payback(None) == "Not recoverable"


def test_zero_installation_cost_gives_zero_payback():
    assert calc.calculate_payback_period(0, 50000) == 0


def test_calculator_rejects_negative_or_invalid_values():
    with pytest.raises(ValueError):
        calc.calculate_annual_savings(-5, 8)
    with pytest.raises(ValueError):
        calc.calculate_annual_savings(1000, -1)
    with pytest.raises(ValueError):
        calc.calculate_payback_period(-100, 5000)
    with pytest.raises(ValueError):
        calc.calculate_annual_savings("abc", 8)


def test_indian_currency_format():
    assert calc.format_inr(350000) == "₹3,50,000"
    assert calc.format_inr(1234567) == "₹12,34,567"
    assert calc.format_inr(950) == "₹950"
    assert calc.payback_in_years_and_months(6.5) == "6 years 6 months"


# ----------------------------------------------------------------------
# 5. Tilt-range warning logic
# ----------------------------------------------------------------------
@pytest.mark.parametrize("tilt, expected", [
    (0, True), (4.9, True), (5, False), (20, False), (45, False), (45.1, True), (60, True),
])
def test_tilt_range_detection(tilt, expected):
    assert mdl.tilt_out_of_range(tilt) is expected


def test_tilt_warning_message_text():
    assert mdl.tilt_warning_message(20) is None
    message = mdl.tilt_warning_message(55)
    assert "outside" in message and "trained" in message and "less reliable" in message


def test_other_range_messages():
    assert mdl.other_range_messages(50, 5, 20) == []
    assert len(mdl.other_range_messages(150, 5, 20)) == 1


# ----------------------------------------------------------------------
# 6. Input validation
# ----------------------------------------------------------------------
def test_valid_inputs_are_accepted():
    clean = mdl.validate_inputs(40, 20, 5.5, 10)
    assert clean["panel_area_m2"] == 40.0


@pytest.mark.parametrize("bad_inputs", [
    (0, 20, 5, 10),                 # zero area
    (-10, 20, 5, 10),               # negative area
    (40, -5, 5, 10),                # negative tilt
    (40, 95, 5, 10),                # tilt above 90
    (40, 20, 0, 10),                # no sunshine
    (40, 20, 5, -1),                # shading below 0
    (40, 20, 5, 101),               # shading above 100
    (float("nan"), 20, 5, 10),      # not a number
    ("abc", 20, 5, 10),             # text
    (None, 20, 5, 10),
])
def test_invalid_inputs_raise_value_error(bad_inputs):
    with pytest.raises(ValueError):
        mdl.validate_inputs(*bad_inputs)


def test_prediction_function_rejects_invalid_input():
    pipe = mdl.load_pipeline(mdl.MODEL_PATH)
    with pytest.raises(ValueError):
        mdl.predict_annual_generation(pipe, 40, 20, 5, 150)


# ----------------------------------------------------------------------
# 7. Animated UI helpers
# ----------------------------------------------------------------------
@pytest.mark.parametrize("mood", ["Noon", "Sunrise", "Sunset"])
def test_background_scene_is_well_formed_svg_for_every_mood(mood):
    import xml.dom.minidom
    svg = ui.scene_svg_document(20, 10, 5.5, mood, background=True)
    xml.dom.minidom.parseString(svg)                      # raises if the SVG is broken
    assert svg.startswith("<svg") and 'viewBox="0 0 1600 900"' in svg


def test_background_css_embeds_the_scene_behind_the_app():
    css = ui.background_css(20, 10, 5.5, "Noon")
    assert css.startswith("<style>") and css.endswith("</style>")
    assert ".stApp" in css and "data:image/svg+xml;base64," in css


@pytest.mark.parametrize("tilt, shading, irradiance", [(0, 0, 3), (60, 100, 7), (25.5, 33.3, 4.2)])
def test_background_scene_handles_extreme_inputs(tilt, shading, irradiance):
    svg = ui.scene_svg_document(tilt, shading, irradiance)
    assert "nan" not in svg.lower().replace("transform", "")
    assert "<svg" in svg


def test_background_roof_follows_tilt():
    flat = ui.scene_svg_document(10, 10, 5)
    steep = ui.scene_svg_document(45, 10, 5)
    assert "rotate(-10.00)" in flat and "rotate(-45.00)" in steep


def test_status_chips_show_current_values():
    chips = ui.status_chips_html(20, 10, 5.5, "Sunset")
    assert "Tilt 20°" in chips and "Shading 10%" in chips and "Sunset" in chips


def test_energy_flow_card_shows_numbers_and_escapes_text():
    html = ui.energy_flow_html(10478, 28.7, 83823, "<b>4.2 years</b>")
    assert 'data-target="10478.00"' in html and 'data-target="83823.00"' in html
    assert "&lt;b&gt;4.2 years&lt;/b&gt;" in html        # text is escaped, no HTML injection
