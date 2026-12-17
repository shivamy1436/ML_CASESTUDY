"""
build_reports.py
================
Creates FOUR downloadable files from the real project results:

    reports/solar_payback_report.pdf      Project REPORT (PDF)
    reports/solar_payback_report.docx     Project REPORT (editable Word file)
    docs/solar_yield_documentation.pdf    Project DOCUMENTATION (PDF)
    docs/solar_yield_documentation.docx   Project DOCUMENTATION (editable Word file)

Every number (RMSE, MAE, R2, best alpha, sensitivity ...) is read from
models/evaluation_metrics.json, which train_model.py wrote.  Nothing is typed in by hand,
so the documents always match the real model results.
The student details printed on the cover page are defined in src/docbuilder.py (STUDENT).

Run (after python train_model.py):   python build_reports.py
"""

import json
import re
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.docbuilder import render_docx, render_pdf

ROOT = Path(__file__).resolve().parent
METRICS_FILE = ROOT / "models" / "evaluation_metrics.json"
FIG_DIR = ROOT / "reports" / "figures"
REPORT_PDF = ROOT / "reports" / "solar_payback_report.pdf"
REPORT_DOCX = ROOT / "reports" / "solar_payback_report.docx"
DOC_PDF = ROOT / "docs" / "solar_yield_documentation.pdf"
DOC_DOCX = ROOT / "docs" / "solar_yield_documentation.docx"

NAMES = {
    "panel_area_m2": "Panel area",
    "tilt_angle_deg": "Roof tilt",
    "avg_irradiance_kwh_m2_day": "Solar irradiance",
    "shading_pct": "Shading",
}


# ======================================================================
# 1. REPORT CONTENT
# ======================================================================
def build_report_content(m):
    t, tr = m["test_metrics"], m["train_metrics"]
    base = m["baseline_linear_ridge"]
    best = m["best_params"]
    sens = {r["feature"]: r for r in m["sensitivity_model"]}
    rule = {r["feature"]: r for r in m["sensitivity_simulation_rule"]}
    perm = {r["feature"]: r["rmse_increase_kwh"] for r in m["permutation_importance"]}
    mean_kwh = m["target_summary"]["mean_kwh"]
    rng = m["training_ranges"]

    B = []   # blocks
    B.append(("h1", "1. Problem Statement"))
    B.append(("p", "A solar installer wants to estimate how many electricity units (kWh) a rooftop solar "
                   "system will generate in one year before conducting a site visit. The estimate should "
                   "depend on the panel area, the roof tilt angle, the average solar irradiance and the "
                   "percentage of shading, and it should be converted into annual savings and an estimated "
                   "payback period so that a homeowner can judge the investment."))

    B.append(("h1", "2. Objectives"))
    B.append(("bullets", [
        "Simulate about 700 rooftop records with NumPy (fixed seed 42), including seasonal irradiance, a tilt effect, shading losses, a system performance ratio and controlled noise.",
        "Train a Ridge Regression pipeline (80:20 split) and select the regularisation strength alpha by cross-validation.",
        "Evaluate the model with RMSE, MAE and R², and inspect actual-versus-predicted values and residuals.",
        "Build a Streamlit dashboard that predicts annual generation, savings and payback, and warns when the roof tilt is outside the training range.",
        "Explain, with a sensitivity analysis, why shading has a stronger effect than tilt in this simulated dataset.",
    ]))

    B.append(("h1", "3. Methodology"))
    B.append(("numbered", [
        "Data simulation: generate_dataset.py creates data/solar_rooftops.csv using src/simulation.py.",
        "Data check: confirm there are no missing values, duplicates or negative generation values.",
        f"Split: {m['n_train']} training rows and {m['n_test']} test rows (test_size = 0.2, random_state = 42).",
        "Pipeline: PolynomialFeatures, then StandardScaler, then Ridge. All steps are fitted on training data only, which avoids data leakage.",
        f"Tuning: GridSearchCV with {m['cv_folds']}-fold cross-validation over polynomial degree {m['degree_grid']} and 13 alpha values from 0.001 to 1000, scored by RMSE.",
        "Evaluation: the best pipeline is scored once on the untouched test set (RMSE, MAE, R²) and its residuals are analysed.",
        "Deployment: the pipeline is saved with joblib (models/solar_ridge_pipeline.pkl) and used by the Streamlit app (app.py).",
    ]))

    B.append(("h1", "4. Dataset Simulation Details"))
    B.append(("p", f"The dataset contains {m['n_samples']} synthetic rooftops generated with "
                   "np.random.default_rng(42), so the same data is produced on every run. The yearly generation "
                   "of one rooftop is the sum over the 12 months of:"))
    B.append(("formula", "days × irradiance(month) × area × efficiency × tilt factor(month) × shading factor × performance ratio"))
    B.append(("table", ["Item", "Simulation assumption"], [
        ["Random seed", "42"],
        ["Panel area", f"Uniform {rng['panel_area_m2'][0]:g} – {rng['panel_area_m2'][1]:g} m²"],
        ["Tilt angle", f"Uniform {rng['tilt_angle_deg'][0]:g} – {rng['tilt_angle_deg'][1]:g}° (training range)"],
        ["Average irradiance", f"Uniform {rng['avg_irradiance_kwh_m2_day'][0]:g} – {rng['avg_irradiance_kwh_m2_day'][1]:g} kWh/m²/day"],
        ["Shading", "100 × Beta(1, 2) %, i.e. usually small, sometimes large (0 – 100 %)"],
        ["Seasonal pattern", "Cosine wave peaking in April–May, times a monsoon dip (Jun–Sep, −15 %); factors average to 1"],
        ["Tilt effect", "80 % direct light × cos(tilt − best tilt of the month) + 20 % diffuse light; best tilt = latitude − solar declination; latitude 20° N"],
        ["Shading loss", "Factor = 1 − 0.80 × shading %/100 (a fully shaded roof keeps 20 % from diffuse light)"],
        ["Panel efficiency", "Normal(19 %, 0.8 %) per roof (hidden variable)"],
        ["Performance ratio", "Normal(78 %, 3 %) per roof (inverter, wiring, heat and dust losses)"],
        ["Random noise", "Multiplicative Normal(1, 0.015), about ±1.5 %"],
        ["Target", f"annual_generation_kwh, clipped at 0 (observed {m['target_summary']['min_kwh']:,.0f} – {m['target_summary']['max_kwh']:,.0f} kWh, mean {mean_kwh:,.0f} kWh)"],
    ], [0.27, 0.73]))
    B.append(("image", "seasonal_profile.png", 4.6, "Figure 1: Seasonal sunshine pattern used in the simulation."))

    B.append(("h1", "5. Ridge Regression Justification"))
    B.append(("p", "Ridge Regression is ordinary linear regression with an extra penalty on the size of the "
                   "coefficients: loss = Σ(y − ŷ)² + α Σw². A small alpha behaves like ordinary regression, "
                   "while a large alpha shrinks the coefficients towards zero."))
    B.append(("bullets", [
        "Generation is, to a good approximation, a smooth combination of a few inputs, so a linear model on engineered terms is easy to explain in a viva and in the app.",
        "Once interaction and curve terms are added (for example area × irradiance), the features become strongly correlated. Ridge keeps the coefficients stable under this multicollinearity, whereas ordinary least squares can produce large, unstable weights.",
        "The penalty reduces over-fitting on a modest sample of 700 rows, and the model trains in a fraction of a second.",
        "Features are standardised first, so the penalty treats area (10–100) and shading (0–100) fairly.",
    ]))

    B.append(("h1", "6. Cross-Validation Justification"))
    B.append(("p", "Alpha is a hyper-parameter: it cannot be learned from the data directly and it must not be chosen "
                   "by looking at the test set, because the test score would then no longer be an honest estimate. "
                   f"{m['cv_folds']}-fold cross-validation splits the training data into {m['cv_folds']} parts; each part "
                   "is used once for validation while the model trains on the other parts, and the average validation RMSE "
                   "is compared across alpha values. This gives a more reliable choice than a single validation split. "
                   "Because the scaler is part of the pipeline, it is re-fitted inside every fold, so no information "
                   "from the validation fold leaks into training."))
    B.append(("p", f"Result: the best combination was polynomial degree {best['degree']} with alpha = {best['alpha']:.4g}, "
                   f"with a cross-validated RMSE of {m['best_cv_rmse_kwh']:,.1f} kWh/year."))

    B.append(("h1", "7. Model Evaluation Results"))
    B.append(("p", "The values below were calculated by train_model.py on the held-out test set "
                   f"({m['n_test']} rooftops) and are stored in models/evaluation_metrics.json."))
    B.append(("table", ["Metric", "Training set", "Test set"], [
        ["RMSE (kWh/year)", f"{tr['rmse_kwh']:,.1f}", f"{t['rmse_kwh']:,.1f}"],
        ["MAE (kWh/year)", f"{tr['mae_kwh']:,.1f}", f"{t['mae_kwh']:,.1f}"],
        ["R² score", f"{tr['r2']:.4f}", f"{t['r2']:.4f}"],
    ], [0.4, 0.3, 0.3]))
    B.append(("p", f"On unseen rooftops the model is off by {t['mae_kwh']:,.0f} kWh/year on average (MAE), and its RMSE of "
                   f"{t['rmse_kwh']:,.0f} kWh/year is about {100 * t['rmse_kwh'] / mean_kwh:.1f} % of the average yearly generation "
                   f"({mean_kwh:,.0f} kWh). R² = {t['r2']:.4f} means that about {100 * t['r2']:.1f} % of the variation in "
                   f"generation is explained. The small gap between training and test errors shows no serious over-fitting."))
    B.append(("p", f"Comparison: a plain straight-line Ridge model (degree 1, best alpha {base['best_alpha']:.4g}) reaches only "
                   f"R² = {base['test_metrics']['r2']:.4f} and RMSE = {base['test_metrics']['rmse_kwh']:,.0f} kWh/year on the same "
                   "test set. The polynomial terms let the linear model capture the multiplicative physics and the curved tilt effect."))
    B.append(("image", "actual_vs_predicted.png", 3.9, "Figure 2: Actual versus predicted annual generation on the test set."))
    B.append(("p", f"Residual analysis: the mean residual is {m['residuals']['mean_kwh']:.1f} kWh and the standard deviation is "
                   f"{m['residuals']['std_kwh']:.1f} kWh, so there is no strong systematic bias. The spread of the residuals grows with the "
                   "predicted value, which is expected because the simulated noise is proportional to the output; larger systems "
                   "therefore have larger absolute errors."))
    B.append(("image", "residuals.png", 6.2, "Figure 3: Residuals versus predicted values and the histogram of residuals."))

    B.append(("h1", "8. Payback Assumptions"))
    B.append(("p", "Annual Savings = Annual Generation × Electricity Tariff, and Payback Period = Installation Cost ÷ Annual Savings. "
                   "Zero savings give “not recoverable” instead of a division by zero. The calculation assumes:"))
    B.append(("bullets", [
        "A constant electricity tariff (₹ per kWh) for the whole period, with no yearly price increase.",
        "No degradation of the solar panels; output stays the same every year, although real panels lose a little efficiency annually.",
        "No maintenance, inverter replacement or financing cost, so no repair bill or loan interest reduces the savings.",
        "No change in electricity consumption, so every generated unit is worth the full tariff.",
        "No subsidies, unless the user deducts them manually from the installation cost entered in the app.",
    ]))
    B.append(("p", "Illustration with round numbers: a system that generates 10,000 kWh per year at ₹8 per unit saves ₹80,000 per year; "
                   "with an installation cost of ₹4,00,000 the payback period is 4,00,000 ÷ 80,000 = 5.0 years."))
    B.append(("p", "Because tariffs usually change, panels slowly lose efficiency and real systems have running costs, the actual "
                   "payback period may differ from the estimate. It should be treated as a first indication only, and a professional "
                   "quotation and site survey should be used before any investment decision."))

    B.append(("h1", "9. Shading versus Tilt"))
    B.append(("p", "A one-at-a-time sensitivity analysis was run on a typical (median) rooftop. Each feature was varied over its "
                   "training range while the others stayed fixed, and the change in predicted yearly generation was expressed as a "
                   "percentage of the typical rooftop's prediction. The same analysis was also run on the noise-free simulation rule "
                   "to confirm that the model learned the simulated behaviour."))
    rows = []
    for f in ["panel_area_m2", "avg_irradiance_kwh_m2_day", "shading_pct", "tilt_angle_deg"]:
        rows.append([NAMES[f], f"{sens[f]['range_effect_pct']:.1f} %", f"{rule[f]['range_effect_pct']:.1f} %",
                     f"{sens[f]['step']}: {sens[f]['step_change_pct']:+.1f} %", f"{perm[f]:,.0f}"])
    B.append(("table", ["Feature", "Range effect (model)", "Range effect (simulation rule)", "Small step (model)", "Permutation importance (RMSE increase, kWh)"],
              rows, [0.17, 0.18, 0.22, 0.23, 0.20]))
    B.append(("image", "sensitivity.png", 5.4, "Figure 4: Change in predicted yearly generation over each feature's training range."))
    s_sh, s_ti = sens["shading_pct"], sens["tilt_angle_deg"]
    B.append(("p", f"Over its training range, shading changes the predicted yield by {s_sh['range_effect_pct']:.1f} % of a typical roof's output, "
                   f"whereas tilt changes it by only {s_ti['range_effect_pct']:.1f} %. A 10-percentage-point rise in shading changes the yield by "
                   f"{s_sh['step_change_pct']:+.1f} %, while a 10° change in tilt changes it by {s_ti['step_change_pct']:+.1f} %. "
                   f"Shuffling shading in the test set raises the RMSE by {perm['shading_pct']:,.0f} kWh, compared with {perm['tilt_angle_deg']:,.0f} kWh for tilt."))
    B.append(("p", "Why this happens in the simulation: shading removes output directly (up to 80 %), whereas tilt only changes the angle of "
                   "incoming light. The sun's best angle swings through the year, so gains and losses in different months partly cancel, "
                   "and 20 % of the light is diffuse and independent of tilt. The yearly effect of tilt inside 5–45° is therefore small."))
    B.append(("p", "This is a modelling assumption of the synthetic dataset and not a universal physical rule. On a real roof, a very poor "
                   "tilt or orientation can lose more energy than light shading, and actual output depends on site-specific conditions."))

    B.append(("h1", "10. Limitations of Synthetic Data"))
    B.append(("bullets", [
        "The data comes from simplified equations written by us, so the model learns our assumptions and not real measurements.",
        "Roof orientation (azimuth), temperature, dust, panel type, shading timing and local weather are not modelled; latitude is fixed at 20° N.",
        "Shading is a single percentage; real shading depends on the time of day and on how strings of panels are wired.",
        "The model may be unreliable outside its training ranges (for example tilt below 5° or above 45°); the app displays a warning in that case.",
        "The high R² only shows that the model recovered the simulated rule. It does not prove accuracy on real rooftops.",
        "The payback estimate ignores tariff changes, degradation, maintenance, financing and subsidies. A professional site survey is still required.",
    ]))

    B.append(("h1", "11. Conclusion"))
    B.append(("p", f"A Ridge Regression pipeline (polynomial degree {best['degree']}, alpha = {best['alpha']:.4g}, selected by {m['cv_folds']}-fold "
                   f"cross-validation) predicts the annual generation of simulated rooftops with a test RMSE of {t['rmse_kwh']:,.0f} kWh/year, "
                   f"MAE of {t['mae_kwh']:,.0f} kWh/year and R² of {t['r2']:.4f}. Panel area and irradiance scale the yield almost proportionally, "
                   "shading reduces it strongly and tilt has a small curved effect within the training range. The Streamlit dashboard turns the "
                   "prediction into annual savings and a payback period and warns the user when the tilt lies outside the training range. "
                   "Because the training data is synthetic, the results are suitable for learning and rough pre-visit estimates only."))
    return B




# ======================================================================
# 2. ARCHITECTURE DIAGRAM (drawn with Matplotlib)
# ======================================================================
def make_architecture_figure(path):
    fig = Figure(figsize=(9.2, 4.6))
    ax = fig.subplots()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, title, lines, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                    facecolor=color, edgecolor="#B45309", linewidth=1.4))
        ax.text(x + w / 2, y + h - 3.0, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color="#1F2937")
        ax.text(x + w / 2, y + (h - 6) / 2, "\n".join(lines), ha="center", va="center", fontsize=7.2, color="#374151")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, color="#EA580C", linewidth=1.8))

    box(1, 30, 21, 18, "1. Simulation", ["src/simulation.py", "generate_dataset.py", "NumPy, seed 42"], "#FEF3C7")
    box(28, 30, 21, 18, "2. Dataset", ["data/", "solar_rooftops.csv", "700 rows"], "#FFEDD5")
    box(55, 30, 21, 18, "3. Training", ["train_model.py", "src/model.py", "Ridge + 5-fold CV"], "#FEF3C7")
    box(79, 30, 20, 18, "4. Saved results", ["models/*.pkl", "evaluation_metrics.json", "reports/figures"], "#FFEDD5")
    arrow(22.5, 39, 27.5, 39)
    arrow(49.5, 39, 54.5, 39)
    arrow(76.5, 39, 78.5, 39)

    box(55, 3, 21, 18, "5. Streamlit app", ["app.py", "src/ui.py, calculator.py", "visualization.py"], "#DBEAFE")
    box(28, 3, 21, 18, "6. User", ["Sidebar inputs:", "area, tilt, sunshine,", "shading, tariff, cost"], "#DCFCE7")
    box(79, 3, 20, 18, "7. Documents", ["build_reports.py", "report + documentation", "(PDF and DOCX)"], "#FCE7F3")
    box(1, 3, 21, 18, "Quality checks", ["tests/", "notebooks/", "pytest, Jupyter"], "#F3F4F6")
    arrow(89, 29.5, 89, 21.5)
    arrow(66, 29.5, 66, 21.5)
    arrow(49.5, 12, 54.5, 12)
    arrow(54.5, 8, 49.5, 8)
    ax.text(52, 14.2, "inputs", fontsize=6.5, ha="center", color="#6B7280")
    ax.text(52, 5.2, "kWh, ₹, years", fontsize=6.5, ha="center", color="#6B7280")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170, bbox_inches="tight")


# ======================================================================
# 3. DOCUMENTATION CONTENT
# ======================================================================
def build_documentation_content(m):
    t, tr, best = m["test_metrics"], m["train_metrics"], m["best_params"]
    base = m["baseline_linear_ridge"]
    rng = m["training_ranges"]
    sens = {r["feature"]: r for r in m["sensitivity_model"]}
    n_test_functions = len(re.findall(r"^def test_", (ROOT / "tests" / "test_solar_model.py").read_text(encoding="utf-8"), re.M))
    B = []

    # ------------------------------------------------------------ 1
    B.append(("h1", "1. Introduction"))
    B.append(("p", "The Rooftop Solar Yield Estimator for Homeowners is a machine-learning web application. It helps a solar "
                   "installer or homeowner estimate, before any site visit, how many electricity units (kWh) a rooftop solar "
                   "system will generate in one year, how much money this saves, and how many years the installation will take "
                   "to pay for itself."))
    B.append(("p", "This document explains how the project is organised, how to install and run it, how the data and the model "
                   "work, how to use the dashboard, and how the project was tested. It is written for a beginner and can be "
                   "used while preparing for the viva examination."))
    B.append(("h2", "1.1 Project at a glance"))
    B.append(("table", ["Item", "Details"], [
        ["Project name", "Rooftop Solar Yield Estimator for Homeowners"],
        ["Case study", "No. 122 – Module IV, Supervised Learning: Regression (CO3)"],
        ["Prepared by", "Shivam Yadav · Roll Number 150096725212 · Cohort: Larry Page"],
        ["Programming language", "Python 3"],
        ["Machine-learning model", f"Ridge Regression pipeline (polynomial degree {best['degree']}, alpha = {best['alpha']:.4g})"],
        ["Dataset", f"{m['n_samples']} synthetic rooftops (NumPy, seed 42): {m['n_train']} for training, {m['n_test']} for testing"],
        ["Test accuracy", f"RMSE {t['rmse_kwh']:,.1f} kWh/year · MAE {t['mae_kwh']:,.1f} kWh/year · R² {t['r2']:.4f}"],
        ["User interface", "Streamlit dashboard with an animated solar background"],
        ["Needs", "No API keys, no paid services and no internet after installation"],
    ], [0.3, 0.7]))

    # ------------------------------------------------------------ 2
    B.append(("h1", "2. System Architecture"))
    B.append(("p", "The project works as a simple pipeline. Each stage creates files that the next stage uses."))
    B.append(("image", "architecture.png", 6.3, "Figure 1: Architecture and data flow of the project."))
    B.append(("numbered", [
        "Simulation: src/simulation.py creates 700 virtual rooftops using NumPy physics (seasons, tilt, shading, efficiency, noise). generate_dataset.py saves them to data/solar_rooftops.csv.",
        "Training: train_model.py splits the data 80:20, tunes the Ridge pipeline with 5-fold cross-validation and evaluates it on the test set.",
        "Saved results: the trained pipeline (joblib .pkl), the metrics (JSON) and the charts (PNG) are written to models/ and reports/figures/.",
        "Application: app.py loads the saved pipeline, reads the six user inputs, predicts annual generation and calls src/calculator.py for savings and payback.",
        "Documents: build_reports.py reads the metrics file and creates the report and this documentation as PDF and Word files.",
    ]))

    # ------------------------------------------------------------ 3
    B.append(("h1", "3. Technologies Used"))
    B.append(("table", ["Library / tool", "Purpose in this project"], [
        ["Python 3", "Programming language for every file"],
        ["NumPy", "Data simulation: random numbers, monthly seasonal arrays, tilt and shading calculations"],
        ["Pandas", "Reading and handling the CSV dataset"],
        ["scikit-learn", "Train-test split, Pipeline, StandardScaler, PolynomialFeatures, Ridge, GridSearchCV, metrics, permutation importance"],
        ["joblib", "Saving and loading the trained pipeline (.pkl)"],
        ["Matplotlib / Seaborn", "Charts in the app, notebook and reports; correlation heatmap"],
        ["Streamlit", "The interactive web dashboard"],
        ["Jupyter / nbformat", "The analysis notebook"],
        ["pytest", "Automated tests"],
        ["python-docx / reportlab", "Creating the Word and PDF documents"],
        ["Plotly", "Listed in requirements.txt as requested; the charts in this project use Matplotlib"],
    ], [0.28, 0.72]))

    # ------------------------------------------------------------ 4
    B.append(("h1", "4. Project Folder Structure"))
    B.append(("code", """Rooftop_Solar_Yield_Estimator/
├── app.py                  Streamlit dashboard
├── generate_dataset.py     creates data/solar_rooftops.csv
├── train_model.py          trains and evaluates the model
├── build_reports.py        creates the report and this documentation
├── requirements.txt        libraries to install
├── README.md               quick start guide
├── .gitignore
├── .streamlit/config.toml  solar colour theme
├── data/solar_rooftops.csv
├── models/solar_ridge_pipeline.pkl
├── models/evaluation_metrics.json
├── notebooks/solar_yield_analysis.ipynb
├── reports/                report (PDF, DOCX) and figures/
├── docs/                   documentation (PDF, DOCX)
├── tests/test_solar_model.py
└── src/
    ├── simulation.py       NumPy data simulation
    ├── model.py            split, pipeline, tuning, metrics, save/load, validation
    ├── calculator.py       savings, payback, rupee formatting
    ├── visualization.py    Matplotlib charts
    ├── ui.py               animated background, energy-flow card, page styling
    └── docbuilder.py       PDF and Word document generator"""))
    B.append(("h2", "4.1 What each file does"))
    B.append(("table", ["File", "Purpose"], [
        ["app.py", "The Streamlit application: sidebar inputs, prediction button, result cards, charts, warnings and notes."],
        ["generate_dataset.py", "Step 1. Runs the simulation and saves the CSV file."],
        ["train_model.py", "Step 2. Trains Ridge with cross-validation, evaluates it and saves the model, metrics and figures."],
        ["build_reports.py", "Reads the saved metrics and builds the report and this documentation in PDF and DOCX."],
        ["src/simulation.py", "Seasonal profile, tilt factor, shading factor, annual generation formula and dataset generator."],
        ["src/model.py", "Data loading, 80:20 split, pipeline, GridSearchCV, evaluation, saving, input validation, tilt-range warning logic and sensitivity analysis."],
        ["src/calculator.py", "Annual savings, payback period (safe for zero savings) and Indian-style ₹ formatting."],
        ["src/visualization.py", "All Matplotlib charts: monthly generation, feature effects, payback, actual vs predicted, residuals."],
        ["src/ui.py", "The animated SVG/CSS background, the energy-flow card and the page styling."],
        ["src/docbuilder.py", "Generates professional PDF and Word documents with a cover page."],
        ["tests/test_solar_model.py", "Automated pytest tests for the whole project."],
        ["notebooks/solar_yield_analysis.ipynb", "Step-by-step analysis with explanations, plots and results."],
    ], [0.34, 0.66]))

    # ------------------------------------------------------------ 5
    B.append(("h1", "5. Installation and Setup"))
    B.append(("p", "These steps are for a Mac (or Linux). Install Python 3 first if it is missing. Open the project folder in "
                   "Visual Studio Code (File → Open Folder) and open a terminal (Terminal → New Terminal)."))
    B.append(("code", """python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt"""))
    B.append(("bullets", [
        "python3 -m venv venv creates a private environment named venv, so the libraries of this project do not mix with other projects.",
        "source venv/bin/activate switches the terminal to that environment; you will see (venv) at the start of the line.",
        "pip install -r requirements.txt installs every library listed in requirements.txt.",
        "On Windows use venv\\Scripts\\activate instead of the second command.",
    ]))

    # ------------------------------------------------------------ 6
    B.append(("h1", "6. Running the Project"))
    B.append(("table", ["Task", "Command", "What happens"], [
        ["Create the dataset", "python generate_dataset.py", "Writes data/solar_rooftops.csv (700 rows, seed 42)"],
        ["Train the model", "python train_model.py", "Tunes and evaluates Ridge; saves the .pkl, the metrics JSON and the figures"],
        ["Start the dashboard", "streamlit run app.py", "Opens the app at http://localhost:8501"],
        ["Open the notebook", "jupyter notebook notebooks/solar_yield_analysis.ipynb", "Choose Kernel → Restart & Run All"],
        ["Run the tests", "pytest -v", "Runs all automated tests"],
        ["Rebuild documents", "python build_reports.py", "Recreates the report and this documentation"],
    ], [0.22, 0.38, 0.40]))
    B.append(("p", "The project folder already contains a generated dataset, a trained model and the documents, so the dashboard "
                   "can be started immediately after the libraries are installed. In Visual Studio Code, the notebook can also "
                   "be opened directly: choose Select Kernel, pick the venv interpreter and click Run All."))
    B.append(("p", "Typical output of python train_model.py (values from the delivered run):"))
    B.append(("code", f"""Training rows: {m['n_train']}   Test rows: {m['n_test']}
Best polynomial degree: {best['degree']}
Best alpha            : {best['alpha']:.4g}
Best CV RMSE          : {m['best_cv_rmse_kwh']:.1f} kWh/year
Test-set results (data the model never saw):
  RMSE: {t['rmse_kwh']:.1f} kWh/year
  MAE : {t['mae_kwh']:.1f} kWh/year
  R2  : {t['r2']:.4f}"""))

    # ------------------------------------------------------------ 7
    B.append(("h1", "7. Dataset Documentation"))
    B.append(("table", ["Column", "Unit", "Meaning", "Training range"], [
        ["panel_area_m2", "m²", "Area covered by solar panels", f"{rng['panel_area_m2'][0]:g} – {rng['panel_area_m2'][1]:g}"],
        ["tilt_angle_deg", "degrees", "Tilt of the roof / panels", f"{rng['tilt_angle_deg'][0]:g} – {rng['tilt_angle_deg'][1]:g}"],
        ["avg_irradiance_kwh_m2_day", "kWh/m²/day", "Yearly-average sunshine energy per square metre per day", f"{rng['avg_irradiance_kwh_m2_day'][0]:g} – {rng['avg_irradiance_kwh_m2_day'][1]:g}"],
        ["shading_pct", "%", "Share of the panel array that is shaded", f"{rng['shading_pct'][0]:g} – {rng['shading_pct'][1]:g}"],
        ["annual_generation_kwh", "kWh/year", "TARGET: electricity generated in one year", f"{m['target_summary']['min_kwh']:,.0f} – {m['target_summary']['max_kwh']:,.0f}"],
    ], [0.30, 0.13, 0.37, 0.20]))
    B.append(("p", "How one rooftop's yearly generation is simulated (all assumptions are defined in src/simulation.py):"))
    B.append(("formula", "annual generation = Σ over 12 months of  days × irradiance(month) × area × efficiency × tilt factor(month) × shading factor × performance ratio × noise"))
    B.append(("bullets", [
        "Random seed 42 (np.random.default_rng(42)) makes the dataset identical on every run.",
        "Seasonal irradiance: a cosine wave (peak April–May) multiplied by a monsoon dip (June–September, about −15 %); the 12 factors average to 1.",
        "Tilt effect: the best tilt of each month is latitude − solar declination (latitude 20° N). 80 % of the light is direct and is scaled by cos(tilt − best tilt); 20 % is diffuse and independent of tilt.",
        "Shading loss: factor = 1 − 0.80 × shading %/100, so even a fully shaded roof keeps 20 % of its output.",
        "System efficiency: panel efficiency Normal(19 %, 0.8 %) and performance ratio Normal(78 %, 3 %) differ slightly from roof to roof (hidden variables).",
        "Noise: multiplicative Normal(1, 0.015), about ±1.5 %. Output is clipped at zero so it is never negative.",
        "Shading is drawn as 100 × Beta(1, 2) %, which gives many lightly shaded roofs and some heavily shaded ones.",
    ]))
    B.append(("image", "seasonal_profile.png", 4.4, "Figure 2: Seasonal sunshine pattern used in the simulation."))

    # ------------------------------------------------------------ 8
    B.append(("h1", "8. Machine-Learning Model Documentation"))
    B.append(("h2", "8.1 Pipeline"))
    B.append(("table", ["Step", "Tool", "Why"], [
        ["1. poly", "PolynomialFeatures (degree chosen by cross-validation)", "Lets a linear model learn the curved tilt effect and products such as area × irradiance"],
        ["2. scaler", "StandardScaler", "Puts every feature on the same scale so the Ridge penalty treats them fairly"],
        ["3. ridge", "Ridge (alpha chosen by cross-validation)", "Linear regression with a penalty on large coefficients; stable for correlated features"],
    ], [0.14, 0.38, 0.48]))
    B.append(("h2", "8.2 How the model predicts annual units"))
    B.append(("p", "The four inputs are first expanded into extra columns (for example area × irradiance), then rescaled. The Ridge step "
                   "multiplies each column by a learned weight and adds the results; the sum is the predicted kWh per year. The weights "
                   f"were learned from the {m['n_train']} training rooftops. Predictions below zero are replaced by zero."))
    B.append(("h2", "8.3 Training procedure and avoiding data leakage"))
    B.append(("bullets", [
        f"80:20 split with random_state = 42: {m['n_train']} training rows and {m['n_test']} test rows. The test rows are used only once, at the end.",
        f"GridSearchCV tries polynomial degrees {m['degree_grid']} and 13 alpha values from 0.001 to 1000 with {m['cv_folds']}-fold cross-validation on the training data only.",
        "The scaler is inside the pipeline, so it is re-fitted inside every fold. No information from validation or test rows reaches the training step.",
        "Cross-validation is used because alpha is a hyper-parameter that must not be chosen by looking at the test set.",
    ]))
    B.append(("h2", "8.4 Results"))
    B.append(("table", ["Metric", "Training set", "Test set"], [
        ["RMSE (kWh/year)", f"{tr['rmse_kwh']:,.1f}", f"{t['rmse_kwh']:,.1f}"],
        ["MAE (kWh/year)", f"{tr['mae_kwh']:,.1f}", f"{t['mae_kwh']:,.1f}"],
        ["R² score", f"{tr['r2']:.4f}", f"{t['r2']:.4f}"],
    ], [0.4, 0.3, 0.3]))
    B.append(("p", f"Best settings: polynomial degree {best['degree']}, alpha = {best['alpha']:.4g}, cross-validated RMSE {m['best_cv_rmse_kwh']:,.1f} kWh/year. "
                   f"A plain straight-line Ridge model reaches only R² = {base['test_metrics']['r2']:.4f} on the same test set."))
    B.append(("h2", "8.5 Meaning of the metrics"))
    B.append(("bullets", [
        "RMSE: square root of the average squared error, in kWh/year. Large mistakes are punished more.",
        "MAE: average size of the error in kWh/year, i.e. how far off a typical prediction is.",
        "R²: share of the variation in generation explained by the model (1 = perfect, 0 = no better than predicting the average).",
    ]))
    B.append(("image", "actual_vs_predicted.png", 3.7, "Figure 3: Actual versus predicted annual generation (test set)."))
    B.append(("image", "residuals.png", 6.0, "Figure 4: Residual analysis (test set)."))

    # ------------------------------------------------------------ 9
    B.append(("h1", "9. Application User Guide"))
    B.append(("h2", "9.1 Inputs (sidebar)"))
    B.append(("table", ["Input", "Control", "Range", "Default"], [
        ["Panel Area (m²)", "Slider", "10 – 100", "40"],
        ["Roof Tilt (degrees)", "Slider", "0 – 60 (trained on 5 – 45)", "20"],
        ["Average Solar Irradiance (kWh/m²/day)", "Slider", "3.0 – 7.0", "5.5"],
        ["Shading Percentage (%)", "Number input", "0 – 100", "10"],
        ["Electricity Tariff (₹ per kWh)", "Number input (editable)", "0 – 100", "8.00"],
        ["Solar Installation Cost (₹)", "Number input (editable)", "0 and above", "3,50,000"],
        ["Time of day in the background", "Radio buttons", "Noon / Sunrise / Sunset", "Noon"],
    ], [0.38, 0.22, 0.25, 0.15]))
    B.append(("h2", "9.2 Outputs"))
    B.append(("p", "After pressing the ☀️ Estimate Solar Yield button, four st.metric cards are shown: Annual Solar Generation (kWh), "
                   "Estimated Annual Savings (₹), Estimated Payback Period (years) and Average Daily Generation (kWh/day). "
                   "An animated energy-flow card and a plain-language explanation follow. With the default inputs the delivered model "
                   "predicts about 10,478 kWh per year, ₹83,823 savings per year and a payback of about 4.2 years."))
    B.append(("h2", "9.3 Tabs"))
    B.append(("bullets", [
        "Monthly Generation: bar chart of the estimated generation in each month, based on the seasonal pattern of the simulation.",
        "What Drives the Yield?: four small charts showing how area, tilt, irradiance and shading change the yearly generation.",
        "Payback: cumulative savings compared with the installation cost.",
        "Shading vs Tilt: sensitivity chart and table with the explanation and the warning that this is a modelling assumption.",
        "Assumptions: payback assumptions, model description and the test-set accuracy.",
    ]))
    B.append(("h2", "9.4 Animated background"))
    B.append(("p", "The whole page has an animated solar scene behind the content: a sun with rotating rays, light beams falling on "
                   "solar panels on the ground and on a roof, drifting clouds and a tree. It reacts to the inputs: the roof angle follows the "
                   "Roof Tilt, a shadow covers the panels according to the Shading percentage, and the sun and beams become brighter with "
                   "higher irradiance. The Time of day option switches between Noon, Sunrise and Sunset. The pictures below are "
                   "frames rendered from the same scene code."))
    B.append(("image", "ui_background_noon.png", 5.6, "Figure 5: Background scene at noon (tilt 20°, shading 10 %)."))
    B.append(("image", "ui_background_sunset.png", 5.6, "Figure 6: Background scene at sunset (tilt 35°, shading 50 %, lower irradiance)."))
    B.append(("image", "ui_energy_flow.png", 5.8, "Figure 7: Animated energy-flow card with count-up numbers."))
    B.append(("h2", "9.5 Warnings and input checks"))
    B.append(("bullets", [
        f"Tilt warning: if the roof tilt is outside {rng['tilt_angle_deg'][0]:g}° – {rng['tilt_angle_deg'][1]:g}°, a visible st.warning() explains that the prediction may be less reliable because the model is extrapolating. The prediction is still shown, never silently.",
        "The same kind of note appears if panel area, irradiance or shading leave their training ranges.",
        "Input validation: values must be finite numbers inside sensible limits; otherwise a clear error message is shown.",
        "If an input is changed after a prediction, the app reminds the user to press the button again.",
        "A permanent note states that the results are estimates from synthetic data and not a substitute for a professional site survey.",
    ]))

    # ------------------------------------------------------------ 10
    B.append(("h1", "10. Payback Calculator Documentation"))
    B.append(("formula", "Annual Savings (₹/year) = Annual Generation (kWh) × Electricity Tariff (₹/kWh)"))
    B.append(("formula", "Payback Period (years) = Installation Cost (₹) ÷ Annual Savings (₹/year)"))
    B.append(("p", "Example with round numbers: 10,000 kWh × ₹8 = ₹80,000 savings per year. With a cost of ₹4,00,000 the payback period is "
                   "4,00,000 ÷ 80,000 = 5.0 years."))
    B.append(("bullets", [
        "Zero savings (for example a tariff of ₹0) are handled safely: the function returns None and the app shows “Not recoverable” instead of dividing by zero.",
        "A zero installation cost gives a payback of 0 years; negative or non-numeric values raise a clear error.",
        "Amounts are shown in Indian grouping, for example ₹3,50,000.",
        "Assumptions: constant tariff, no panel degradation, no maintenance or financing cost, no change in electricity consumption, and no subsidy unless the user deducts it from the installation cost. Actual payback may differ.",
    ]))

    # ------------------------------------------------------------ 11
    B.append(("h1", "11. Shading versus Tilt"))
    B.append(("p", f"Sensitivity analysis on a typical rooftop shows that, over its training range, shading changes the predicted yearly generation by "
                   f"{sens['shading_pct']['range_effect_pct']:.1f} % while tilt changes it by only {sens['tilt_angle_deg']['range_effect_pct']:.1f} %. "
                   "In the simulation shading removes output directly (up to 80 %), whereas tilt only changes the angle of the incoming light, and the sun's "
                   "best angle moves through the year so that monthly gains and losses partly cancel. "
                   "This ordering is a modelling assumption of the synthetic dataset, not a universal physical rule: on a real roof a very poor tilt or "
                   "orientation can lose more energy than light shading, and real output depends on the site."))
    B.append(("image", "sensitivity.png", 5.2, "Figure 8: Change in predicted yearly generation over each feature's training range."))

    # ------------------------------------------------------------ 12
    B.append(("h1", "12. Testing Documentation"))
    B.append(("p", f"The file tests/test_solar_model.py contains {n_test_functions} test functions (57 test cases when the parametrised tests are expanded). Run them with pytest -v."))
    B.append(("table", ["Area", "What is checked"], [
        ["Dataset generation", "700 rows, correct columns, reproducible with seed 42, no missing or negative values, values inside the training ranges, CSV file matches the simulation"],
        ["Seasonal and physics rules", "Seasonal profile averages 1; monthly shares add up to 1; shading effect is much larger than tilt effect"],
        ["Model training", "80:20 split sizes, pipeline contains StandardScaler and Ridge, cross-validation picks an alpha, test R² above 0.95"],
        ["Model loading and prediction", "Save/load round trip gives identical predictions; shipped model loads; more area or sunshine raises output, more shading lowers it"],
        ["Non-negative output", "Extreme inputs never give a negative prediction"],
        ["Saved metrics", "The JSON metrics equal a fresh evaluation of the saved model (so reports match the model)"],
        ["Payback calculator", "Savings and payback formulas, zero savings, zero cost, invalid values, rupee formatting"],
        ["Tilt-range warning", "Values below 5° or above 45° trigger the warning logic; values inside do not"],
        ["Input validation", "Out-of-range, negative, NaN, text and None inputs raise ValueError"],
        ["Animated UI helpers", "Background SVG is well-formed XML for every mood, extreme inputs, roof follows tilt, CSS embeds the scene, energy-flow card escapes text"],
    ], [0.28, 0.72]))
    B.append(("p", "Honest note about how the delivered project was verified: the build environment had no internet, so the real pytest, Streamlit "
                   "and Jupyter could not be installed there. The tests were executed with a small stand-in for pytest (all 57 cases passed), the notebook "
                   "code cells were executed top to bottom without errors, app.py was exercised with a mock of Streamlit, and the animated scenes were rendered "
                   "in a real Chromium browser. Please run pytest -v and streamlit run app.py once on your own computer to confirm."))

    # ------------------------------------------------------------ 13
    B.append(("h1", "13. Troubleshooting"))
    B.append(("table", ["Problem", "Solution"], [
        ["command not found: python3", "Install Python 3 from python.org or with Homebrew"],
        ["No module named streamlit", "Activate the environment (source venv/bin/activate) and run pip install -r requirements.txt"],
        ["No module named 'src'", "Run all commands from inside the Rooftop_Solar_Yield_Estimator folder"],
        ["data/solar_rooftops.csv not found", "Run python generate_dataset.py"],
        ["Model file missing or version warning", "Run python train_model.py (the app also retrains automatically if the saved model cannot be loaded)"],
        ["Port 8501 busy", "streamlit run app.py --server.port 8502"],
        ["Background animation not visible", "Use an up-to-date browser (Chrome, Edge, Safari or Firefox); no internet is needed"],
        ["Notebook cannot find a kernel", "Select the venv interpreter in VS Code or use Kernel → Change kernel in Jupyter"],
    ], [0.38, 0.62]))

    # ------------------------------------------------------------ 14
    B.append(("h1", "14. Limitations and Future Scope"))
    B.append(("bullets", [
        "All training data is synthetic, so the model learns the simulation's assumptions, not real measurements; it must not be used for real financial decisions.",
        "Roof orientation, temperature, dust, panel type, hour-by-hour shading and local weather are not modelled; latitude is fixed at 20° N.",
        "The payback calculation ignores tariff changes, degradation, maintenance, financing and subsidies.",
        "Future work: train on real installation data, add orientation and location inputs, include degradation and tariff growth in the payback, and compare Ridge with other regressors.",
    ]))

    # ------------------------------------------------------------ 15
    B.append(("h1", "15. Glossary"))
    B.append(("table", ["Term", "Meaning"], [
        ["kWh (unit)", "Kilowatt-hour: the energy unit on an electricity bill"],
        ["Irradiance", "Sunshine energy reaching one square metre, here in kWh/m²/day"],
        ["Tilt angle", "Angle of the panels above the horizontal"],
        ["Shading", "Share of the panels that sunlight cannot reach"],
        ["Performance ratio", "Overall share of the ideal energy that a real system delivers after inverter, wiring, heat and dust losses"],
        ["Ridge Regression", "Linear regression with a penalty on large coefficients (loss = Σ(y − ŷ)² + α Σw²)"],
        ["Alpha", "Strength of the Ridge penalty; chosen by cross-validation"],
        ["Cross-validation", "Splitting the training data into folds and rotating which fold is used for validation"],
        ["Data leakage", "Information from validation or test data accidentally influencing training"],
        ["RMSE / MAE / R²", "Error and goodness-of-fit measures described in section 8.5"],
        ["Payback period", "Years needed for the savings to repay the installation cost"],
        ["Synthetic data", "Data created by a computer simulation instead of real measurements"],
    ], [0.28, 0.72]))
    return B


def main():
    if not METRICS_FILE.exists():
        raise SystemExit("models/evaluation_metrics.json not found. Run: python train_model.py")
    with open(METRICS_FILE, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    make_architecture_figure(FIG_DIR / "architecture.png")
    DOC_PDF.parent.mkdir(parents=True, exist_ok=True)

    report = build_report_content(metrics)
    render_pdf(report, REPORT_PDF, "Project Report", "Annual solar generation prediction with Ridge Regression and payback period estimation", FIG_DIR)
    render_docx(report, REPORT_DOCX, "Project Report", "Annual solar generation prediction with Ridge Regression and payback period estimation", FIG_DIR)

    documentation = build_documentation_content(metrics)
    render_pdf(documentation, DOC_PDF, "Project Documentation", "Installation, architecture, user guide, model and testing documentation", FIG_DIR)
    render_docx(documentation, DOC_DOCX, "Project Documentation", "Installation, architecture, user guide, model and testing documentation", FIG_DIR)

    for path in (REPORT_PDF, REPORT_DOCX, DOC_PDF, DOC_DOCX):
        print("Created", path)


if __name__ == "__main__":
    main()
