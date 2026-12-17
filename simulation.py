"""
simulation.py
=============
Creates the SYNTHETIC rooftop-solar dataset using NumPy.

Why synthetic?  We do not have real installer data, so we build a small
"virtual world" whose rules are based on simple solar-energy physics.
The machine-learning model later has to LEARN these rules from the data.

How one rooftop's yearly generation is calculated (simplified):

    For every month m:
        monthly_energy = days_in_month
                         x irradiance_that_month   (kWh/m2/day, seasonal)
                         x panel_area              (m2)
                         x panel_efficiency        (~19 %)
                         x tilt_factor_that_month  (0..1)
                         x shading_factor          (0..1)
                         x performance_ratio       (~78 %: inverter, wiring, heat, dust)

    annual_generation = sum of the 12 monthly values  x  small random noise

Everything below is an ASSUMPTION of this project, not a universal law.
"""

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# 1. Fixed settings (change them here, they are used everywhere)
# ----------------------------------------------------------------------
SEED = 42                 # fixed random seed -> same dataset every run
N_SAMPLES = 700           # number of synthetic rooftops

FEATURE_COLUMNS = [
    "panel_area_m2",
    "tilt_angle_deg",
    "avg_irradiance_kwh_m2_day",
    "shading_pct",
]
TARGET_COLUMN = "annual_generation_kwh"

# Ranges used to CREATE the training data ("training range").
# The Streamlit app compares the user's input with these ranges.
TRAINING_RANGES = {
    "panel_area_m2": (10.0, 100.0),
    "tilt_angle_deg": (5.0, 45.0),          # the app slider allows 0-60 on purpose
    "avg_irradiance_kwh_m2_day": (3.0, 7.0),
    "shading_pct": (0.0, 100.0),
}

# Physical assumptions
LATITUDE_DEG = 20.0        # representative latitude (northern India), panels face south
PANEL_EFFICIENCY_MEAN = 0.19   # 19 % module efficiency (typical modern panel)
PANEL_EFFICIENCY_STD = 0.008
PERFORMANCE_RATIO_MEAN = 0.78  # 78 % overall system performance ratio
PERFORMANCE_RATIO_STD = 0.03
NOISE_STD = 0.015          # extra 1.5 % random measurement noise
DIFFUSE_SHARE = 0.20       # 20 % of sunlight is scattered (diffuse) -> not tilt sensitive
SHADING_LOSS_COEFFICIENT = 0.80  # 100 % shading removes 80 % of the output (diffuse light remains)

# Calendar helpers
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DAYS_IN_MONTH = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
MID_MONTH_DAY_OF_YEAR = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])


# ----------------------------------------------------------------------
# 2. Seasonal irradiance pattern
# ----------------------------------------------------------------------
def seasonal_profile():
    """
    Relative sunshine for each month (12 numbers whose average is exactly 1.0).

    * A smooth cosine wave: strongest sun around April-May, weakest in Dec-Jan.
    * A monsoon dip (June-September): clouds cut sunshine by about 15 %.
    A value of 1.2 means "20 % more sunshine than the yearly average".
    """
    months = np.arange(12)
    wave = 1.0 + 0.20 * np.cos(2 * np.pi * (months - 3.5) / 12)   # peak ~ Apr/May
    monsoon_dip = np.ones(12)
    monsoon_dip[5:9] = 0.85                                        # Jun, Jul, Aug, Sep
    profile = wave * monsoon_dip
    return profile / profile.mean()                                # average = 1.0


def monthly_irradiance(avg_irradiance):
    """
    Turn yearly-average irradiance (kWh/m2/day) into 12 monthly values.
    Input shape (n,)  ->  output shape (n, 12).
    """
    avg_irradiance = np.asarray(avg_irradiance, dtype=float)
    return avg_irradiance[:, None] * seasonal_profile()[None, :]


# ----------------------------------------------------------------------
# 3. Tilt effect
# ----------------------------------------------------------------------
def solar_declination_deg():
    """Sun's declination for the middle of each month (+23.45 in June, -23.45 in December)."""
    return 23.45 * np.sin(np.radians(360.0 * (284 + MID_MONTH_DAY_OF_YEAR) / 365.0))


def best_tilt_by_month():
    """
    At solar noon the ideal tilt of a south-facing panel is  latitude - declination.
    (Panel surface then faces the sun directly.)  Result: 12 numbers in degrees.
    """
    return LATITUDE_DEG - solar_declination_deg()


def monthly_tilt_factor(tilt_deg):
    """
    How much of the available sunlight a panel catches in each month (0..1).

    * Direct sunlight: proportional to cos(angle between panel normal and the sun).
      The angle is |tilt - ideal tilt of that month|.
    * Diffuse sunlight (20 %): treated as independent of tilt.
    Input shape (n,)  ->  output shape (n, 12).
    """
    tilt_deg = np.asarray(tilt_deg, dtype=float)
    angle_off = np.radians(tilt_deg[:, None] - best_tilt_by_month()[None, :])
    direct = np.clip(np.cos(angle_off), 0.0, 1.0)
    return DIFFUSE_SHARE + (1.0 - DIFFUSE_SHARE) * direct


def annual_tilt_factor(tilt_deg):
    """
    Yearly tilt factor = monthly tilt factors averaged with the sunshine of each month
    as weights (sunny months matter more).  Output shape (n,).
    """
    tilt_deg = np.atleast_1d(np.asarray(tilt_deg, dtype=float))
    weights = DAYS_IN_MONTH * seasonal_profile()
    return (monthly_tilt_factor(tilt_deg) * weights).sum(axis=1) / weights.sum()


# ----------------------------------------------------------------------
# 4. Shading effect
# ----------------------------------------------------------------------
def shading_factor(shading_pct):
    """
    Fraction of output that survives shading (1.0 = no shading).
    Simple straight-line loss:  factor = 1 - 0.80 x (shading% / 100).
    """
    shading_pct = np.asarray(shading_pct, dtype=float)
    return 1.0 - SHADING_LOSS_COEFFICIENT * (shading_pct / 100.0)


# ----------------------------------------------------------------------
# 5. Annual generation
# ----------------------------------------------------------------------
def annual_generation_clean(area_m2, tilt_deg, avg_irradiance, shading_pct,
                            efficiency=PANEL_EFFICIENCY_MEAN,
                            performance_ratio=PERFORMANCE_RATIO_MEAN):
    """
    Annual generation (kWh/year) WITHOUT random noise, using average efficiency and
    performance ratio.  This is the 'ground truth rule' of the simulated world.
    All inputs can be single numbers or NumPy arrays of the same length.
    """
    area_m2 = np.atleast_1d(np.asarray(area_m2, dtype=float))
    tilt_deg = np.atleast_1d(np.asarray(tilt_deg, dtype=float))
    avg_irradiance = np.atleast_1d(np.asarray(avg_irradiance, dtype=float))
    shading_pct = np.atleast_1d(np.asarray(shading_pct, dtype=float))
    efficiency = np.asarray(efficiency, dtype=float)
    performance_ratio = np.asarray(performance_ratio, dtype=float)

    # (n, 12) energy that falls on one m2 of a tilted panel in each month
    monthly_sun = monthly_irradiance(avg_irradiance) * DAYS_IN_MONTH[None, :]
    monthly_sun = monthly_sun * monthly_tilt_factor(tilt_deg)
    yearly_sun_per_m2 = monthly_sun.sum(axis=1)           # kWh/m2/year on the panel

    energy = (yearly_sun_per_m2 * area_m2 * efficiency
              * shading_factor(shading_pct) * performance_ratio)
    return np.clip(energy, 0.0, None)


def monthly_share(tilt_deg):
    """
    Share of the yearly energy produced in each month (12 numbers that add up to 1).
    Used by the app to split the model's yearly prediction into a monthly bar chart.
    """
    weights = DAYS_IN_MONTH * seasonal_profile() * monthly_tilt_factor([tilt_deg])[0]
    return weights / weights.sum()


# ----------------------------------------------------------------------
# 6. Build the whole dataset
# ----------------------------------------------------------------------
def generate_dataset(n_samples=N_SAMPLES, seed=SEED):
    """
    Create the synthetic dataset and return it as a pandas DataFrame.

    Features are drawn at random (uniform unless stated):
        panel area            10 - 100 m2
        tilt angle             5 - 45 degrees
        average irradiance     3 - 7 kWh/m2/day
        shading percentage     0 - 100 % (Beta(1,2): shading is usually small, sometimes large)
    Two hidden quantities add realistic scatter: panel efficiency and performance ratio
    differ a little from roof to roof.  A final 1.5 % noise mimics measurement error.
    """
    rng = np.random.default_rng(seed)          # fixed seed -> reproducible numbers

    area = rng.uniform(*TRAINING_RANGES["panel_area_m2"], n_samples)
    tilt = rng.uniform(*TRAINING_RANGES["tilt_angle_deg"], n_samples)
    irradiance = rng.uniform(*TRAINING_RANGES["avg_irradiance_kwh_m2_day"], n_samples)
    shading = 100.0 * rng.beta(1.0, 2.0, n_samples)

    # hidden roof-to-roof differences (not saved in the CSV)
    efficiency = np.clip(rng.normal(PANEL_EFFICIENCY_MEAN, PANEL_EFFICIENCY_STD, n_samples), 0.15, 0.23)
    perf_ratio = np.clip(rng.normal(PERFORMANCE_RATIO_MEAN, PERFORMANCE_RATIO_STD, n_samples), 0.65, 0.88)

    energy = annual_generation_clean(area, tilt, irradiance, shading, efficiency, perf_ratio)

    noise = rng.normal(1.0, NOISE_STD, n_samples)   # controlled random noise (about +-1.5 %)
    energy = np.clip(energy * noise, 0.0, None)     # never negative

    df = pd.DataFrame({
        "panel_area_m2": area.round(2),
        "tilt_angle_deg": tilt.round(2),
        "avg_irradiance_kwh_m2_day": irradiance.round(2),
        "shading_pct": shading.round(2),
        "annual_generation_kwh": energy.round(2),
    })
    return df
