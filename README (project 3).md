# Forest Fires: Predicting Fire Size and Severity

**Summative Lab · Module 3 · Regression, Classification and CRISP-DM**

A data science project that uses weather and fire-index records to look for links with wildfire size, builds regression and classification models, and reports honestly on what the data can and cannot tell a firefighting team.

The full analysis is in `Forest_Fires_Prevention_lab.ipynb`.

---

## Project overview

**Scenario:** I act as a junior data scientist at a forestry management company. The goal is to support planning for crews and equipment by understanding which conditions are linked to larger fires.

**Questions explored**
1. Which weather and fire-index variables are linked to the size of a fire?
2. Can fire size be predicted better than by simply guessing the average?
3. Can fires that are larger than typical be flagged reliably?

**Headline result:** the available data carries very little signal. Every model is only slightly better than its benchmark (or no better), so the models should not be used to drive operational decisions. Reporting that clearly is part of the deliverable.

---

## Dataset

- **Source:** [UCI Machine Learning Repository, Forest Fires](https://archive.ics.uci.edu/dataset/162/forest+fires) (dataset id `162`)
- **Size:** 517 recorded fires from Montesinho Natural Park, Portugal
- **Columns:**

| Variable | Description |
|---|---|
| `X`, `Y` | Cell on a 9 x 9 map grid of the park |
| `month`, `day` | Month and day of the week of the fire |
| `FFMC`, `DMC`, `DC`, `ISI` | Four fire-weather indices |
| `temp`, `RH`, `wind`, `rain` | Temperature, relative humidity, wind speed and rainfall |
| `area` | Burned area in hectares (target) |

**Limitations of the data:** it has no vegetation, elevation or distance-to-town information, and it only covers days when a fire happened. It can describe the size of recorded fires, but it cannot estimate the chance of a fire on any given day.

---

## Repository contents

| File / folder | Description |
|---|---|
| `Forest_Fires_Prevention_lab.ipynb` | The complete analysis notebook |
| `forest_fires.zip` / `forestfires.csv` | Local backup copy of the data, used only if the UCI download fails |
| `tableau_data/` | CSV files created by the optional Step 10 export (generated when the notebook is run) |
| `README.md` | This file |

---

## How the notebook is organised (CRISP-DM)

| Phase | Notebook steps | What happens |
|---|---|---|
| 1. Business understanding | Introduction | Problem definition and benchmarks |
| 2. Data understanding | Steps 1-2 | Load the data and run EDA |
| 3. Data preparation | Step 3 | Feature engineering and one shared train/test split |
| 4. Modelling | Steps 4, 6, 7 | OLS regression, Ridge, Lasso and logistic regression |
| 5. Evaluation | Steps 5-8 | Model comparison, diagnostics, cross-validation, VIF |
| 6. Deployment | Steps 9-10 | Findings, recommendations and optional Tableau export |

### Methods in brief

- **Target:** `log(1 + area)`, because fire size is extremely skewed (median 0.52 ha, maximum 1,090.84 ha) and 47.8% of fires have zero recorded area.
- **Features created:** `log_ISI`, a rain yes/no flag, a weekend flag, centred weather variables, squared and interaction terms, and season indicators (winter is the reference group).
- **Shared split:** 413 training fires and 104 test fires, stratified on the "large fire" label and used by every model so comparisons are fair.
- **Regression:** a ladder of OLS models (M0 to M5), compared with R², adjusted R², AIC and BIC, then Ridge and Lasso with cross-validated penalties.
- **Classification:** logistic regression predicting whether a fire is above the median size (0.52 ha). Model A uses weather only; Model B adds season and map location.
- **Checks:** residual plots, Q-Q plots, Jarque-Bera and Breusch-Pagan tests, Cook's distance, Lasso path and stability across 20 splits, repeated 5-fold cross-validation, and VIF for multicollinearity.

---

## Key findings

**Data**
- The five largest fires account for 38.1% of all recorded burned area.
- Individual weather variables are only weakly correlated with fire size (largest absolute correlation with `log_area` is 0.067).
- 68.9% of recorded fires happened in August and September. This shows when fires were recorded, not when they are most likely. There is no clear difference in fire size by season (Kruskal-Wallis p = 0.064).

**Regression**

| Model | Result |
|---|---|
| Average-only benchmark | Test MSE 1.882; repeated CV MSE 1.956 |
| OLS M3 (adds quadratic terms) | Lowest AIC; test MSE 1.749; CV MSE 1.935 |
| Ridge | Lowest CV MSE (1.911), about 2.3% better than the benchmark |
| Lasso | Sets all coefficients to zero at the chosen penalty, matching the benchmark |

**Classification**

| Model | Test accuracy | Test ROC AUC | CV ROC AUC |
|---|---|---|---|
| A: weather only | 0.462 | 0.526 | 0.523 |
| B: + season + location | 0.500 | 0.561 | 0.553 |

Both classifiers sit close to random guessing (AUC 0.5).

**Multicollinearity:** the 8 original predictors are fine (VIF below 5), but the 18 engineered features include high values (for example `season_autumn` at 24.0), which explains unstable OLS coefficients and why Ridge helps.

---

## Recommendations (summary)

- Use **OLS M3** as a simple candidate for explaining patterns, and **Ridge** only as a screening aid. Gains over the benchmark are small.
- **Do not rely on the classifier** for operational decisions.
- Do not use the fire map alone to place equipment, since many map cells have very few records.
- Collect better data: no-fire days, fuel and vegetation, elevation and slope, distance to towns, and response times.
- Next steps to try: non-linear models, a two-stage model (does it burn, then how much), a higher severity threshold such as the 90th percentile, and validation on different years.

---

## Getting started

### Requirements

- Python 3.9+
- Jupyter Notebook or JupyterLab
- Libraries: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `statsmodels`, `scikit-learn`, `ucimlrepo`

```bash
pip install numpy pandas matplotlib seaborn scipy statsmodels scikit-learn ucimlrepo jupyter
```

### Run the notebook

```bash
git clone <your-repository-url>
cd <your-repository-folder>
jupyter notebook Forest_Fires_Prevention_lab.ipynb
```

Then run all cells from top to bottom.

- The notebook downloads the data from UCI (`fetch_ucirepo(id=162)`). If there is no internet connection, it falls back to the local `forest_fires.zip` / `forestfires.csv`, so keep that file in the same folder as the notebook.
- `RANDOM_STATE = 42` is set throughout, so results are repeatable.
- Step 10 is optional and writes its CSV files to a `tableau_data/` folder.

---

## Optional: Tableau export

Step 10 saves these files to `tableau_data/` for building a dashboard:

| File | Contents |
|---|---|
| `fires_tableau.csv` | One row per fire, with model outputs and a Train/Test label |
| `model_comparison.csv` | In-sample R², adjusted R², AIC and BIC for M0 to M5 |
| `heldout_regression_results.csv` | Training and test MSE for each regression model |
| `cross_validation_results.csv` | Repeated cross-validation MSE for the main models |
| `regularization_coefficients.csv` | OLS, Ridge and Lasso coefficients |
| `logistic_coefficients.csv` | Model A coefficients and odds ratios |
| `correlation_matrix_long.csv` | Correlations in long format for a Tableau heatmap |


---

## Limitations

- Only 517 fires and a 104-fire test set, so single-split scores are noisy (repeated cross-validation is used to compensate).
- No no-fire days, so fire probability cannot be estimated.
- Model residuals are not normal, so p-values are interpreted with caution.
- Winter has only 31 fires, so winter comparisons are uncertain.
- "Larger fire" means larger than the median fire (0.52 ha), not "dangerous".

---

## Acknowledgements

- Dataset: P. Cortez and A. Morais, *A Data Mining Approach to Predict Forest Fires using Meteorological Data*, via the UCI Machine Learning Repository.
