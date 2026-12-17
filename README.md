# ☀️ Rooftop Solar Yield Estimator for Homeowners

**Case Study No. 122 · Module IV – Supervised Learning: Regression · CO3**

| | |
|---|---|
| **Project name** | Rooftop Solar Yield Estimator for Homeowners |
| **Student** | Shivam Yadav |
| **Roll number** | 150096725212 |
| **Cohort** | Larry Page |

A beginner-friendly machine-learning project. A solar installer wants to know how many
electricity units (kWh) a rooftop solar system will produce in a year **before** visiting the
site. We simulate rooftop data with NumPy, train a **Ridge Regression** model with
scikit-learn, and deploy a **Streamlit** dashboard that predicts annual generation, yearly
savings (₹) and the payback period.

> ⚠️ All training data is **synthetic**. Predictions are estimates and are **not a substitute for a
> professional site survey**.

---

## 1. Features

- NumPy simulation of **700 rooftops** (seed 42) with seasonal sunshine, tilt effect, shading losses, performance ratio and controlled noise
- Ridge Regression **pipeline** (PolynomialFeatures → StandardScaler → Ridge), 80:20 split, **5-fold cross-validation** to choose alpha
- Metrics: **RMSE, MAE, R²**, actual-vs-predicted plot, residual analysis, feature sensitivity analysis
- Streamlit dashboard: sliders, number inputs, `st.metric` result cards, monthly generation chart, factor-effect charts, payback chart
- **Warning** (`st.warning`) when the roof tilt is outside the training range (5°–45°)
- Payback calculator in ₹ with safe handling of zero savings
- **Animated solar scene as the page BACKGROUND** (behind all content): a sun with rotating rays, light beams falling on solar panels, drifting clouds, a house with a roof array. It reacts to your inputs: the **roof angle follows your tilt**, a **shadow grows with your shading %**, brightness follows irradiance, and a Noon / Sunrise / Sunset switch changes the sky
- Animated energy-flow card (sun → panels → inverter → home → savings) with count-up numbers; hover and fade-in effects on cards, buttons and tabs
- Jupyter notebook, 57 automated tests, PDF + Word report

## 2. Technologies used

Python 3 · NumPy · Pandas · scikit-learn · Matplotlib · Seaborn · Streamlit · Joblib · Jupyter · pytest · python-docx · reportlab
(`plotly` is listed in `requirements.txt` as requested; the charts in this project use Matplotlib.)

## 3. Folder structure and what every file does

```
Rooftop_Solar_Yield_Estimator/
├── app.py                  Streamlit dashboard (the application you demo)
├── generate_dataset.py     Creates data/solar_rooftops.csv
├── train_model.py          Trains + evaluates the model, saves model, metrics and figures
├── build_reports.py        Creates the report AND the documentation (PDF + DOCX) from the real saved metrics
├── requirements.txt        Python libraries to install
├── README.md               This file
├── .gitignore              Files Git should ignore
├── .streamlit/config.toml  Solar colour theme for the app
├── data/
│   └── solar_rooftops.csv          700 synthetic rooftops (4 features + target)
├── models/
│   ├── solar_ridge_pipeline.pkl    Saved trained pipeline (joblib)
│   └── evaluation_metrics.json     RMSE, MAE, R², best alpha, sensitivity results ...
├── notebooks/
│   └── solar_yield_analysis.ipynb  Step-by-step analysis with explanations
├── reports/
│   ├── solar_payback_report.pdf    Report (PDF)
│   ├── solar_payback_report.docx   Report (editable Word file)
│   └── figures/                    PNG charts used in the documents
├── docs/
│   ├── solar_yield_documentation.pdf    Project documentation (PDF)
│   └── solar_yield_documentation.docx   Project documentation (editable Word file)
├── tests/
│   └── test_solar_model.py         Automated pytest tests
└── src/
    ├── __init__.py
    ├── simulation.py       NumPy data simulation (seasons, tilt, shading, noise)
    ├── model.py            Split, pipeline, cross-validation, metrics, save/load, validation, tilt warning, sensitivity
    ├── calculator.py       Annual savings, payback period, ₹ formatting
    ├── ui.py               Animated SVG/CSS scenes and page styling for the app
    ├── visualization.py    All Matplotlib charts
    └── docbuilder.py       Creates the PDF / Word documents (cover page with student details)
```

## 4. Installation (macOS / Linux terminal)

Open the project folder in the terminal (in VS Code: **Terminal → New Terminal**) and run:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python generate_dataset.py
python train_model.py
streamlit run app.py
```

What each line does:

| Command | Meaning |
|---|---|
| `python3 -m venv venv` | Creates a private "virtual environment" folder called `venv` so the project's libraries do not mix with other projects |
| `source venv/bin/activate` | Switches the terminal to that environment (you will see `(venv)` at the start of the line) |
| `pip install -r requirements.txt` | Installs every library the project needs |
| `python generate_dataset.py` | Creates `data/solar_rooftops.csv` |
| `python train_model.py` | Trains the model and saves it to `models/` |
| `streamlit run app.py` | Starts the dashboard; your browser opens at http://localhost:8501 |

The project already **includes** a generated dataset, a trained model and reports, so
`streamlit run app.py` works right after `pip install`. Running the two Python commands again simply recreates them
(the dataset is identical because of seed 42).

*(Windows users: activate with `venv\Scripts\activate` instead.)*

## 5. Other commands

```bash
# Run the notebook (opens in your browser)
jupyter notebook notebooks/solar_yield_analysis.ipynb
#   then choose  Kernel → Restart & Run All

# Run the automated tests
pytest -v

# Re-create the report AND the documentation (PDF + Word) - needs models/evaluation_metrics.json from train_model.py
python build_reports.py
```

**Notebook in VS Code:** install the *Python* and *Jupyter* extensions, open
`notebooks/solar_yield_analysis.ipynb`, click **Select Kernel** (top right) → choose the `venv`
interpreter → **Run All**.

## 6. How to use the app

1. Set **Panel Area**, **Roof Tilt**, **Average Solar Irradiance** and **Shading** in the sidebar.
2. Enter the **Electricity Tariff** (₹/unit) and **Solar Installation Cost** (₹).
3. Press **☀️ Estimate Solar Yield**.
4. Read the four result cards and the explanation, then explore the tabs:
   Monthly Generation · What Drives the Yield? · Payback · Shading vs Tilt · Assumptions.

Move the **Roof Tilt** and **Shading** controls and watch the animated background change (roof angle, shadow on the panels). Try a roof tilt of 55° – a visible **warning** appears because the model was trained only on 5°–45°.

### Expected output

With the default inputs (40 m², 20° tilt, 5.5 kWh/m²/day, 10 % shading, ₹8/unit, ₹3,50,000) the delivered model gives:

| Result card | Value |
|---|---|
| Annual Solar Generation | ≈ 10,478 kWh |
| Estimated Annual Savings | ≈ ₹83,823 |
| Estimated Payback Period | ≈ 4.2 years |

`python train_model.py` prints (delivered run): best polynomial degree 3, best alpha 0.3162,
test RMSE ≈ 784.9 kWh/year, MAE ≈ 555.6 kWh/year, R² ≈ 0.9858. If your library versions differ,
the last digits may differ slightly.

---

## 7. Concepts explained simply (for the viva)

### How does the model predict annual units?
The model receives four numbers (area, tilt, irradiance, shading). The pipeline first creates extra
columns such as *area × irradiance* and *area × irradiance × (1 − shading)*, then rescales every column,
then multiplies each column by a learned weight and adds them up. The sum is the predicted kWh/year.
The weights were learned from 560 training rooftops.

### What is Ridge Regression?
Linear regression finds weights that make predictions close to the true values. **Ridge** adds a
penalty on big weights: `loss = Σ(actual − predicted)² + alpha × Σ(weight²)`.
Small alpha → almost normal regression (can over-fit). Large alpha → weights shrink (can under-fit).
It is suitable here because the engineered columns are correlated with each other, and Ridge keeps the weights stable.

### What is regularisation, and why cross-validation?
Regularisation = the penalty that stops the model from memorising noise. **Alpha** controls its strength
and must be chosen by us. If we chose it by looking at the test set, the test score would be "cheating".
**5-fold cross-validation** cuts the *training* data in 5 parts; each part is used once to check a model trained
on the other 4. The alpha with the lowest average error wins. The test set stays untouched until the very end.

### Data leakage
Leakage = information from validation/test data sneaking into training. We avoid it by splitting first and by placing the
`StandardScaler` **inside** the pipeline so it is re-fitted on training data only (also inside every cross-validation fold).

### RMSE, MAE and R²
- **RMSE** (kWh/year): square root of the average squared error. Big mistakes count extra.
- **MAE** (kWh/year): average size of the error, "we are typically off by this many units".
- **R²**: share of the variation in generation that the model explains (1 = perfect, 0 = no better than the average).

### Payback period
```
Annual Savings (₹/year) = Annual Generation (kWh) × Electricity Tariff (₹/kWh)
Payback Period (years)  = Installation Cost (₹) ÷ Annual Savings (₹/year)
```
If savings are zero the app shows "Not recoverable" (no division by zero).
Assumptions: constant tariff · no panel degradation · no maintenance or financing cost · no change in consumption ·
no subsidy unless you subtract it from the installation cost yourself. Real payback may differ.

### Why does shading matter more than tilt here?
In the **simulated** data, shading removes output directly (up to 80 %), while tilt only changes the
angle of sunlight; between 5° and 45° the yearly effect is small (the sun's best angle changes through the year, and
20 % of light is scattered). The sensitivity analysis shows it numerically: over the training range shading changes the yield by
≈ 97 %, tilt by ≈ 7 %. **This is a modelling assumption of the synthetic dataset, not a universal rule** – on a real roof a
very bad tilt/orientation can matter more, and output depends on the site.

### Simulation assumptions (seed 42)
Area 10–100 m² · tilt 5–45° · irradiance 3–7 kWh/m²/day · shading 100×Beta(1,2) % · latitude 20° N ·
panel efficiency ≈ 19 % · performance ratio ≈ 78 % · 20 % diffuse light · monsoon dip Jun–Sep · noise ≈ ±1.5 %.
Details are in `src/simulation.py` and in the report.

### The dataset (`data/solar_rooftops.csv`)

| Column | Unit | Meaning |
|---|---|---|
| `panel_area_m2` | m² | Area covered by panels |
| `tilt_angle_deg` | degrees | Roof/panel tilt |
| `avg_irradiance_kwh_m2_day` | kWh/m²/day | Yearly-average sunshine energy |
| `shading_pct` | % (0–100) | Share of the array that is shaded |
| `annual_generation_kwh` | kWh/year | **Target** to predict |

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `command not found: python3` | Install Python 3 from python.org or `brew install python` |
| `(venv)` not shown / `No module named streamlit` | Run `source venv/bin/activate`, then `pip install -r requirements.txt` |
| `ModuleNotFoundError: No module named 'src'` | Run commands from inside the `Rooftop_Solar_Yield_Estimator` folder |
| `FileNotFoundError: data/solar_rooftops.csv` | Run `python generate_dataset.py` |
| App says model missing / version warning | Run `python train_model.py` (the app also retrains automatically if the saved model cannot be loaded) |
| Port 8501 is busy | `streamlit run app.py --server.port 8502` |
| Notebook cannot find the kernel | In VS Code choose the `venv` interpreter; in Jupyter use *Kernel → Change kernel* |
| Animated scene looks blank | Use an up-to-date browser (Chrome, Edge, Safari, Firefox); the scene is plain SVG + CSS and needs no internet |
| Tests cannot import modules | Run `pytest` from the project root folder |
| ₹ symbol shows as a box in Word | Choose a font that supports ₹ (Calibri, Arial, Segoe UI) |

## 9. What was tested when this project was built (honest summary)

Executed and passing in the build environment (Python 3.12, no internet): dataset generation,
model training, model save/load, metric JSON, all 57 test cases, the notebook code (all 24 code cells run top to bottom
without errors), PDF/DOCX report generation (rendered and visually checked).
**Not possible in that offline environment:** installing the real `pytest`, `streamlit`, `plotly` and `jupyter`. The tests were
run with a small stand-in for pytest, and `app.py` was exercised with a mock `streamlit` module (all inputs, the button, the tilt warning and
zero-savings case); the animated scenes were rendered and checked in a real Chromium browser (no console errors, desktop and phone width), but the full page inside Streamlit was not seen. Please run `pytest -v` and `streamlit run app.py` once on your Mac to confirm on the real tools.
