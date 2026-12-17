"""
app.py  -  ☀️ Rooftop Solar Yield Estimator (Streamlit dashboard)

Run:   streamlit run app.py

The app loads the trained Ridge pipeline, asks for the roof details in the sidebar,
and shows the predicted yearly generation, savings and payback period.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Make the "src" folder importable
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src import ui                                                      # noqa: E402
from src import visualization as viz                                    # noqa: E402
from src.calculator import (                                            # noqa: E402
    calculate_annual_savings, calculate_payback_period, format_inr,
    format_payback, payback_in_years_and_months,
)
from src.model import (                                                 # noqa: E402
    NICE_NAMES, baseline_from_data, load_metrics, load_or_train_pipeline,
    other_range_messages, predict_annual_generation, predict_frame,
    sensitivity_table, tilt_warning_message, validate_inputs,
)
from src.simulation import (                                            # noqa: E402
    FEATURE_COLUMNS, MONTH_NAMES, TRAINING_RANGES, monthly_share,
)

# ----------------------------------------------------------------------
# Page setup and solar-themed styling
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Rooftop Solar Yield Estimator",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(ui.GLOBAL_CSS, unsafe_allow_html=True)   # sunny theme, animations, hover effects


# ----------------------------------------------------------------------
# Load model and metrics (cached so they load only once)
# ----------------------------------------------------------------------
@st.cache_resource
def get_pipeline():
    return load_or_train_pipeline()


@st.cache_data
def get_metrics():
    return load_metrics()


pipeline = get_pipeline()
metrics = get_metrics()

# Training ranges: taken from the saved metrics file (or from the defaults)
if metrics and "training_ranges" in metrics:
    ranges = {k: tuple(v) for k, v in metrics["training_ranges"].items()}
else:
    ranges = dict(TRAINING_RANGES)
tilt_low, tilt_high = ranges["tilt_angle_deg"]


def predict_many(frame):
    """Helper for charts: predictions for many rows at once."""
    return predict_frame(pipeline, frame)


# ----------------------------------------------------------------------
# Header (title is real Streamlit text; the animated scene follows after the inputs are read)
# ----------------------------------------------------------------------
st.title("☀️ Rooftop Solar Yield Estimator")
st.caption("Estimate annual electricity generation (kWh units), savings and payback period "
           "before a site visit - powered by a Ridge Regression model.")

# ----------------------------------------------------------------------
# Sidebar: all inputs
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown(ui.SIDEBAR_LOGO, unsafe_allow_html=True)
    st.header("🏠 Roof & Site Details")
    panel_area = st.slider("Panel Area (m²)", min_value=10, max_value=100, value=40, step=1,
                           help="Total area covered by solar panels. Roughly 5-6 m² per kW of panels.")
    roof_tilt = st.slider("Roof Tilt (degrees)", min_value=0, max_value=60, value=20, step=1,
                          help=f"The model was trained on tilts from {tilt_low:g}° to {tilt_high:g}°.")
    irradiance = st.slider("Average Solar Irradiance (kWh/m²/day)", min_value=3.0, max_value=7.0,
                           value=5.5, step=0.1,
                           help="Yearly average sunshine energy reaching one square metre per day.")
    shading = st.number_input("Shading Percentage (%)", min_value=0.0, max_value=100.0,
                              value=10.0, step=1.0,
                              help="Share of the panel area that is shaded (trees, buildings, water tanks).")

    st.header("💰 Money Details")
    tariff = st.number_input("Electricity Tariff (₹ per kWh unit)", min_value=0.0, max_value=100.0,
                             value=8.0, step=0.5, format="%.2f",
                             help="What you pay your electricity company for one unit.")
    cost = st.number_input("Solar Installation Cost (₹)", min_value=0.0, max_value=100000000.0,
                           value=350000.0, step=10000.0, format="%.0f",
                           help="Total cost after deducting any subsidy yourself.")

    st.header("🌤️ Scene")
    mood = st.radio("Time of day in the background", ["Noon", "Sunrise", "Sunset"], horizontal=True)

    st.caption(f"Training range for tilt: {tilt_low:g}° – {tilt_high:g}°")
    predict_clicked = st.button("☀️ Estimate Solar Yield", type="primary")
    st.markdown(
        "<p class='small-note'>Estimates only. Based on synthetic data. "
        "Get a professional site survey before investing.</p>",
        unsafe_allow_html=True,
    )

current_inputs = {
    "panel_area_m2": float(panel_area),
    "tilt_angle_deg": float(roof_tilt),
    "avg_irradiance_kwh_m2_day": float(irradiance),
    "shading_pct": float(shading),
    "tariff": float(tariff),
    "cost": float(cost),
}

# ----------------------------------------------------------------------
# Animated page BACKGROUND (sun, light beams, panels, house) - reacts to tilt, shading, irradiance
# ----------------------------------------------------------------------
st.markdown(ui.background_css(roof_tilt, shading, irradiance, mood), unsafe_allow_html=True)   # animated page background
st.markdown(ui.status_chips_html(roof_tilt, shading, irradiance, mood), unsafe_allow_html=True)
st.info(
    "📌 **Important:** predictions are estimates based on **synthetic training data**. "
    "They are **not a substitute for a professional site survey**."
)

# ----------------------------------------------------------------------
# Tilt warning (shown immediately, before and after prediction)
# ----------------------------------------------------------------------
tilt_message = tilt_warning_message(roof_tilt, ranges)
if tilt_message:
    st.warning(tilt_message, icon="⚠️")
for text in other_range_messages(panel_area, irradiance, shading, ranges):
    st.warning(text + " Reliability may be lower.", icon="⚠️")

# ----------------------------------------------------------------------
# Prediction (only when the button is pressed)
# ----------------------------------------------------------------------
if predict_clicked:
    try:
        validate_inputs(panel_area, roof_tilt, irradiance, shading)   # input validation
        generation = predict_annual_generation(pipeline, panel_area, roof_tilt, irradiance, shading)
        savings = calculate_annual_savings(generation, tariff)
        years = calculate_payback_period(cost, savings)              # None if savings are zero

        # Extra insight: how much do shading and tilt cost this roof?
        no_shade = predict_annual_generation(pipeline, panel_area, roof_tilt, irradiance, 0)
        shading_loss_pct = 100 * (no_shade - generation) / no_shade if no_shade > 0 else 0.0
        tilt_grid = pd.DataFrame([current_inputs] * 41)[FEATURE_COLUMNS]
        tilt_grid["tilt_angle_deg"] = [tilt_low + i * (tilt_high - tilt_low) / 40 for i in range(41)]
        best_in_range = float(predict_many(tilt_grid).max())
        tilt_loss_pct = max(0.0, 100 * (best_in_range - generation) / best_in_range) if best_in_range > 0 else 0.0

        st.session_state["result"] = {
            "inputs": current_inputs, "generation": generation, "savings": savings,
            "years": years, "shading_loss_pct": shading_loss_pct, "tilt_loss_pct": tilt_loss_pct,
        }
    except ValueError as error:
        st.error(f"Please check your inputs: {error}")

result = st.session_state.get("result")

if result is None:
    # Welcome screen before the first prediction
    st.markdown(
        """
        <div class="card">
          <h4>👋 How to use this estimator</h4>
          <ol>
            <li>Enter the <b>panel area, roof tilt, sunshine and shading</b> in the sidebar.</li>
            <li>Enter your <b>electricity tariff</b> and the <b>installation cost</b> in ₹.</li>
            <li>Press <b>☀️ Estimate Solar Yield</b> to see yearly generation, savings and payback.</li>
          </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    if result["inputs"] != current_inputs:
        st.info("You changed an input after the last estimate. "
                "Press **☀️ Estimate Solar Yield** to update the results.")

    gen = result["generation"]
    sav = result["savings"]
    yrs = result["years"]
    used = result["inputs"]

    # ------------------------------------------------------------------
    # Key results (st.metric cards)
    # ------------------------------------------------------------------
    st.subheader("📊 Your Estimate")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Annual Solar Generation", f"{gen:,.0f} kWh",
              help="Predicted electricity units produced in one year.")
    c2.metric("Estimated Annual Savings", format_inr(sav),
              help="Annual generation × electricity tariff.")
    c3.metric("Estimated Payback Period", format_payback(yrs),
              help="Installation cost ÷ annual savings.")
    c4.metric("Average Daily Generation", f"{gen / 365:,.1f} kWh/day")

    # Animated energy-flow card with count-up numbers
    components.html(ui.energy_flow_html(gen, gen / 365, sav, format_payback(yrs)), height=345)

    # ------------------------------------------------------------------
    # Plain-language explanation
    # ------------------------------------------------------------------
    if yrs is None:
        payback_text = ("With zero annual savings the installation cost can never be recovered, "
                        "so the payback period is shown as <b>not recoverable</b>.")
    else:
        payback_text = (f"Dividing the installation cost of <b>{format_inr(used['cost'])}</b> by the yearly savings "
                        f"gives a payback of about <b>{yrs:.1f} years</b> "
                        f"({payback_in_years_and_months(yrs)}).")
    st.markdown(
        f"""
        <div class="card">
          <h4>📝 What do these numbers mean?</h4>
          <p>A <b>{used['panel_area_m2']:g} m²</b> array at <b>{used['tilt_angle_deg']:g}°</b> tilt,
          with <b>{used['avg_irradiance_kwh_m2_day']:g} kWh/m²/day</b> of sunshine and
          <b>{used['shading_pct']:g}%</b> shading, is estimated to generate about
          <b>{gen:,.0f} kWh (units) per year</b> - roughly {gen / 365:,.1f} units per day.</p>
          <p>At <b>₹{used['tariff']:.2f} per unit</b> this saves about <b>{format_inr(sav)} per year</b>.
          {payback_text}</p>
          <p>For this roof, shading is estimated to reduce output by about
          <b>{result['shading_loss_pct']:.1f}%</b>, while the tilt costs about
          <b>{result['tilt_loss_pct']:.1f}%</b> compared with the best tilt in the training range.
          Actual payback may differ (see the assumptions tab).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------------------------
    # Charts and notes in tabs
    # ------------------------------------------------------------------
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📅 Monthly Generation", "🔍 What Drives the Yield?", "💰 Payback",
        "⚖️ Shading vs Tilt", "ℹ️ Assumptions",
    ])

    with tab1:
        shares = monthly_share(used["tilt_angle_deg"])
        monthly_kwh = gen * shares
        st.pyplot(viz.plot_monthly_generation(monthly_kwh))
        st.caption("The model predicts the yearly total. The monthly split uses the seasonal sunshine "
                   "pattern of the simulation (strong spring sun, monsoon dip, weaker winter) "
                   "- it is an estimate, not a month-by-month forecast.")
        table = pd.DataFrame({"Month": MONTH_NAMES, "Estimated generation (kWh)": monthly_kwh.round(0)})
        with st.expander("Show monthly numbers"):
            st.dataframe(table, hide_index=True)

    with tab2:
        st.write("Each chart changes **one** input over its training range while the other three "
                 "stay at your values. The orange dot is your input.")
        st.pyplot(viz.plot_feature_effects(
            predict_many, {c: used[c] for c in FEATURE_COLUMNS}, ranges))

    with tab3:
        st.pyplot(viz.plot_payback(used["cost"], sav))
        st.caption("Savings line is straight because the tariff is assumed constant and the panels "
                   "are assumed not to degrade.")

    with tab4:
        st.markdown("#### Why does shading matter more than tilt here?")
        st.write(
            "In the **simulated** dataset, shading cuts the output of the shaded panels directly "
            "(a fully shaded roof keeps only about 20 % of its output from scattered light), so going "
            "from 0 % to 100 % shading removes most of the energy. Tilt only changes the angle at which "
            "sunlight meets the panel; between 5° and 45° the yearly loss is small because the sun's best "
            "angle changes through the year (so gains and losses in different months partly cancel) and "
            "part of the light is scattered and does not depend on tilt.")
        st.warning(
            "This is a **modelling assumption of the synthetic dataset**, not a universal physical "
            "rule. On a real roof, a very poor tilt or orientation can lose more energy than light "
            "shading, and actual output depends on site-specific conditions.", icon="⚠️")
        if metrics and "sensitivity_model" in metrics:
            sens_df = pd.DataFrame(metrics["sensitivity_model"])
        else:
            base = baseline_from_data(pd.DataFrame(
                {c: [(ranges[c][0] + ranges[c][1]) / 2] for c in FEATURE_COLUMNS}))
            sens_df, _ = sensitivity_table(predict_many, base, ranges)
        st.pyplot(viz.plot_sensitivity_bars(sens_df))
        show = pd.DataFrame({
            "Feature": [NICE_NAMES[f] for f in sens_df["feature"]],
            "Change over training range (%)": sens_df["range_effect_pct"].round(1),
            "Small step": sens_df["step"],
            "Effect of that step (%)": sens_df["step_change_pct"].round(1),
        })
        st.dataframe(show, hide_index=True)
        st.caption("Computed from the trained model for a typical (median) rooftop.")

    with tab5:
        st.markdown(
            """
            #### Payback assumptions
            - **Constant electricity tariff** - the price per unit never changes.
            - **No panel degradation** - output stays the same every year.
            - **No maintenance or financing cost** - no repairs, inverter replacement or loan interest.
            - **No change in electricity consumption** - every generated unit is worth the tariff.
            - **No subsidies** unless you deduct them from the installation cost yourself.

            **Formulas:** Annual Savings = Annual Generation × Tariff &nbsp;|&nbsp;
            Payback Period = Installation Cost ÷ Annual Savings.

            Actual payback may differ because tariffs change, panels slowly lose efficiency, and
            real systems have running costs.

            #### About the model
            A Ridge Regression pipeline (polynomial features → StandardScaler → Ridge) trained on
            700 **synthetic** rooftops. It is meant for learning and quick pre-visit estimates only.
            """
        )
        if metrics:
            t = metrics["test_metrics"]
            st.markdown(
                f"**Test-set accuracy of the saved model:** RMSE = {t['rmse_kwh']:,.0f} kWh/year, "
                f"MAE = {t['mae_kwh']:,.0f} kWh/year, R² = {t['r2']:.4f}.")

st.divider()
st.caption("☀️ Rooftop Solar Yield Estimator · Case Study 122 · Module IV – Supervised Learning: Regression · "
           "Developed by Shivam Yadav (Roll No. 150096725212, Cohort: Larry Page). "
           "Estimates from synthetic data - not a substitute for a professional site survey.")
