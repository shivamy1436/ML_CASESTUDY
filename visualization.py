"""
visualization.py
================
All charts of the project.  Every function RETURNS a Matplotlib Figure.

We build figures with `Figure(...)` instead of `plt.figure(...)` so that they never
open a window.  That makes them safe to use inside Streamlit, in scripts that only
save PNG files, and in the report builder.
"""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.calculator import format_inr
from src.model import NICE_NAMES
from src.simulation import FEATURE_COLUMNS, MONTH_NAMES

# Solar colour palette
AMBER = "#F59E0B"
ORANGE = "#EA580C"
DEEP = "#B45309"
SKY = "#0EA5E9"
GREEN = "#16A34A"
GREY = "#6B7280"
CREAM = "#FFF8E7"
DARK = "#1F2937"

AXIS_LABELS = {
    "panel_area_m2": "Panel area (m²)",
    "tilt_angle_deg": "Roof tilt (degrees)",
    "avg_irradiance_kwh_m2_day": "Irradiance (kWh/m²/day)",
    "shading_pct": "Shading (%)",
}


def _style(ax, title=None, xlabel=None, ylabel=None):
    """Common clean look for all axes."""
    if title:
        ax.set_title(title, fontsize=12, fontweight="bold", color=DARK, loc="left")
    if xlabel:
        ax.set_xlabel(xlabel, color=DARK)
    if ylabel:
        ax.set_ylabel(ylabel, color=DARK)
    ax.grid(True, alpha=0.25)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=DARK)


def plot_monthly_generation(monthly_kwh, title="Estimated monthly generation"):
    """Bar chart of the 12 monthly values (kWh)."""
    fig = Figure(figsize=(8, 3.8))
    ax = fig.subplots()
    monthly_kwh = np.asarray(monthly_kwh, dtype=float)
    colors = [ORANGE if v == monthly_kwh.max() else AMBER for v in monthly_kwh]
    bars = ax.bar(MONTH_NAMES, monthly_kwh, color=colors, edgecolor=DEEP, linewidth=0.6)
    for bar, value in zip(bars, monthly_kwh):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,.0f}",
                ha="center", va="bottom", fontsize=7.5, color=DARK)
    ax.axhline(monthly_kwh.mean(), color=GREY, linestyle="--", linewidth=1,
               label=f"Monthly average: {monthly_kwh.mean():,.0f} kWh")
    ax.set_ylim(0, monthly_kwh.max() * 1.15)
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    _style(ax, title, None, "Energy (kWh)")
    fig.tight_layout()
    return fig


def plot_feature_effects(predict_fn, inputs, ranges):
    """
    2 x 2 charts: change ONE input over its training range (others fixed at the user's
    values) and show the predicted yearly generation.  A dot marks the user's value.
    `predict_fn` takes a DataFrame and returns an array of kWh/year.
    """
    fig = Figure(figsize=(9, 6))
    axes = fig.subplots(2, 2).ravel()
    for ax, feature in zip(axes, FEATURE_COLUMNS):
        low, high = ranges[feature]
        xs = np.linspace(low, high, 60)
        frame = pd.DataFrame([inputs] * len(xs), columns=FEATURE_COLUMNS)
        frame[feature] = xs
        ys = predict_fn(frame)
        ax.plot(xs, ys, color=AMBER, linewidth=2.5)
        ax.fill_between(xs, ys, alpha=0.15, color=AMBER)
        here = pd.DataFrame([inputs], columns=FEATURE_COLUMNS)
        ax.scatter([inputs[feature]], predict_fn(here), color=ORANGE, s=60, zorder=5,
                   edgecolor="white")           # orange dot = the user's input
        ax.set_ylim(bottom=0)
        _style(ax, NICE_NAMES[feature], AXIS_LABELS[feature], "kWh / year")
    fig.suptitle("How each input changes the yearly generation (others kept fixed)",
                 fontsize=12, fontweight="bold", color=DARK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_sensitivity_bars(sens_df, title="Effect of each feature over its training range"):
    """Horizontal bars: % change in yearly yield between the lowest and highest outcome."""
    fig = Figure(figsize=(8, 3.6))
    ax = fig.subplots()
    table = sens_df.sort_values("range_effect_pct")
    names = [NICE_NAMES[f] for f in table["feature"]]
    colors = [ORANGE if f == "shading_pct" else (SKY if f == "tilt_angle_deg" else AMBER)
              for f in table["feature"]]
    bars = ax.barh(names, table["range_effect_pct"], color=colors, edgecolor=DEEP, linewidth=0.6)
    for bar, value in zip(bars, table["range_effect_pct"]):
        ax.text(value, bar.get_y() + bar.get_height() / 2, f" {value:.1f} %",
                va="center", fontsize=9, color=DARK)
    ax.set_xlim(0, table["range_effect_pct"].max() * 1.18)
    _style(ax, title, "Change in yearly generation (% of a typical rooftop's yield)", None)
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(y_true, y_pred, title="Actual vs predicted (test set)"):
    fig = Figure(figsize=(5.6, 5))
    ax = fig.subplots()
    ax.scatter(y_true, y_pred, s=22, color=AMBER, edgecolor=DEEP, linewidth=0.4, alpha=0.85)
    lim = [0, max(np.max(y_true), np.max(y_pred)) * 1.05]
    ax.plot(lim, lim, color=GREY, linestyle="--", label="Perfect prediction")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.legend(frameon=False)
    _style(ax, title, "Actual generation (kWh/year)", "Predicted generation (kWh/year)")
    fig.tight_layout()
    return fig


def plot_residuals(y_pred, residuals, title="Residual analysis (test set)"):
    """Left: residual vs predicted.  Right: histogram of residuals."""
    fig = Figure(figsize=(9.5, 4))
    ax1, ax2 = fig.subplots(1, 2)
    ax1.scatter(y_pred, residuals, s=22, color=AMBER, edgecolor=DEEP, linewidth=0.4, alpha=0.85)
    ax1.axhline(0, color=GREY, linestyle="--")
    _style(ax1, "Residuals vs predicted", "Predicted generation (kWh/year)",
           "Residual = actual - predicted (kWh)")
    ax2.hist(residuals, bins=25, color=AMBER, edgecolor=DEEP)
    ax2.axvline(0, color=GREY, linestyle="--")
    _style(ax2, "Distribution of residuals", "Residual (kWh)", "Number of rooftops")
    fig.suptitle(title, fontsize=12, fontweight="bold", color=DARK, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_payback(installation_cost, annual_savings, years=25):
    """Cumulative savings versus the installation cost; the lines cross at the payback."""
    fig = Figure(figsize=(8, 3.8))
    ax = fig.subplots()
    t = np.linspace(0, years, 100)
    ax.plot(t, annual_savings * t, color=AMBER, linewidth=2.8, label="Cumulative savings")
    ax.axhline(installation_cost, color=DEEP, linestyle="--", label=f"Installation cost ({format_inr(installation_cost)})")
    if annual_savings > 0 and installation_cost / annual_savings <= years:
        pb = installation_cost / annual_savings
        ax.scatter([pb], [installation_cost], color=ORANGE, s=90, zorder=5, edgecolor="white")
        ax.annotate(f"Payback ≈ {pb:.1f} years", (pb, installation_cost),
                    textcoords="offset points", xytext=(10, -22), color=DARK, fontweight="bold")
    ax.legend(frameon=False, loc="upper left")
    _style(ax, "When do the savings repay the installation cost?", "Years", "Rupees (₹)")
    fig.tight_layout()
    return fig


def plot_seasonal_profile(profile, title="Seasonal sunshine pattern used in the simulation"):
    """Relative monthly sunshine (1.0 = yearly average)."""
    fig = Figure(figsize=(7, 3.4))
    ax = fig.subplots()
    ax.plot(MONTH_NAMES, profile, marker="o", color=ORANGE, linewidth=2.2)
    ax.axhline(1.0, color=GREY, linestyle="--", linewidth=1)
    _style(ax, title, None, "Relative sunshine (1.0 = average)")
    fig.tight_layout()
    return fig
