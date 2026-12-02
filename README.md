# Weather-Aware Retail Price, Demand, and Inventory Forecasting

Built on `Consolidated Data (2024-26).xlsx` (161,587 rows, 6 stores, 61 items, 2024-01-01 to 2026-08-31).

**Read `Research_Report.docx` first** — it states what was run, the results, and the limitations.

## Dashboards & User Interfaces

This project includes two interfaces built on top of the saved models (nothing is retrained on startup):

### 1. Simple UI Dashboard (Quick Operational Lookup)

A streamlined interface designed for quick daily store operations.

* **Inputs:** Select the **Forecast Date**, **Number of Horizons** (forecast days), **Supermarket Location**, and **Item Name**.

* **Outputs:** Instantly generates and displays the **Price**, **Demand**, and **Inventory Support** data for the selected item and store.

### 2. Full Analytical Dashboard (`dashboard.py`)

A comprehensive Streamlit interface for deep-dive modeling, scenario analysis, explainability, and comparing price representations.

## Repository Structure

| Path | Content | 
| ----- | ----- | 
| `src/` | All Python modules (`data_loader`, `data_cleaning`, `inventory_calculation`, `negative_sales_analysis`, `eda`, `statistical_analysis`, `hierarchical_regression`, `nonlinear_weather`, `feature_engineering`, `feature_selection`, `price_demand_analysis`, `price_model`, `demand_model`, `weather_ablation`, `model_evaluation`, `explainability`, `forecasting`, `scenario_analysis`, `inventory_recommendations`, `dashboard`, `report_builder`, `optional_backends`, `tests`) | 
| `outputs/models/` | Trained models (`joblib`) — demand (`HistGB-Poisson`, `RandomForest`, `Ridge-ARX`, planned-price and weather-scenario variants) and price (`HistGB`, `RandomForest`, `Ridge-ARX`) for horizons 1/7/14/30 | 
| `outputs/*.csv, *.xlsx, figs/` | Every result table and figure used in the report | 
| `outputs/Research_Report.docx` | Main academic report (25 sections + EDA + precipitation sections) | 
| `outputs/EDA_Report.docx`, `Statistical_Weather_Analysis_Report.docx`, `PriceDemand_Relationship_Report.docx`, `Model_Comparison_Report.docx` | Separate specialized reports listed in the project specification | 
| `outputs/Processed_Dataset_Inventory.xlsx` | Full processed dataset, inventory columns, continuous daily calendar, and negative-sales sheet | 
| `outputs/forecast_export_all_active_series_30d.csv/.xlsx`, `inventory_recommendations_all_active_series_7d.csv` | Forecast and inventory exports for the 253 active store-item series (origin `2026-08-31`) | 
| `outputs/precip_*.csv`, `figs/precipitation_analysis.png` | Dedicated precipitation analysis | 

## Quickstart & Running the Project

The saved `outputs/` directory already contains the trained models and results, so you can launch the dashboards immediately without re-running the pipeline.

```
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set dataset path (default: data/Consolidated Data (2024-26).xlsx)
export RETAIL_DATA="/path/to/Consolidated Data (2024-26).xlsx"

# 3. Launch the Full Analytical Dashboard
cd src
streamlit run dashboard.py

# (Optional) Launch the Simple UI Dashboard
# streamlit run simpleUI.py   <-- update filename if named differently

# 4. Run leakage and sanity tests
python test_pipeline.py

# 5. (Optional) Re-run the entire pipeline from scratch (takes 1–1.5 hours on one CPU)
./run_pipeline.sh

```

## Price Representation (Actual vs. Positive Adjusted Detrended Price)

The system supports two selectable price representations. In the full dashboard sidebar, use **Select Price Representation** to choose between *Actual Price*, *Positive Adjusted Detrended Price*, or *Compare both side by side*. Switching modes updates all charts, statistics, forecasts, scenarios, and downloads without retraining.

* **Definition:** $\text{Raw detrended} = \text{Actual MRP} - \text{Trend forecast at origin}$. Positive adjusted detrended price is $P = \text{raw detrended} + c$, where $c = \max(0, 0.01 - \min(\text{training raw detrended price}))$, computed per store-item series from training rows only and frozen (`outputs/price_adjustment_constants.csv`; series without training data fall back to item-level, then global, training minimums). Validation/test/forecast data are never shifted independently; held-out values $\le 0$ are counted and flagged, never clipped.

* **Trend:** Causal (uses prices up to the origin only), selected via chronological validation among 90d rolling mean, 90d/180d linear, and damped Holt (`outputs/trend_method_selection.csv`, `price_trend_config.json`), and extrapolated over the horizon. STL was not used.

* **Reconstruction:** $\widehat{\text{detrended}} = \hat{P} - c$; $\widehat{\text{Actual MRP}} = \text{trend forecast} + \widehat{\text{detrended}}$. Reconstructed prices $\le 0$ are flagged (`Flag` column), not replaced. Revenue and business-facing prices always display reconstructed **actual** rupees; $P$ is strictly an analytical representation.

* **Models & Artefacts:** Both pipelines are trained and evaluated independently on the same chronological split (`outputs/models/price_dt_*`, `demand_dt_*`). To process newly arrived data, append rows to the raw Excel file, re-run `data_cleaning.py`, and apply `price_representation.apply_frozen` to reuse saved constants.

* **Comparison & Limits:** See `outputs/Price_Representation_Comparison_Report.docx` and `price_representation_report_table.csv` for measured accuracy and paired significance tests (`demand_representation_paired_tests.csv`). Weather scenarios (hot/rainy/dry) exist in Actual mode only; in detrended mode, price scenarios multiply $P$ (implied MRP changes are displayed).

## Honest Implementation Status

* **Run & Verified:** Data inspection, negative-sales investigation, inventory-movement tracking, EDA, weather statistics (correlations, FDR, hierarchical regressions with clustered errors, spline/threshold analysis), price-demand analysis, leak-safe features (verified with a future-corruption unit test), demand and price models (`RandomForest`, `HistGradientBoosting`, `Ridge-ARX`, baselines including `Croston-SBA`), hyperparameter tuning, ablation A–D, rolling-origin validation, conformal intervals, integrated forecast + back-test, scenarios, inventory logic, and automated report generation.

* **Not Run (Optional Backends):** `SARIMA/SARIMAX`, `XGBoost`, `LightGBM`, `CatBoost`, stacked `LSTM`, `SHAP`, and `pygam` were not installed for the reported results. Untested scaffolding exists in `src/optional_backends.py`. Substitutions used: `scikit-learn` `HistGradientBoosting`/`RandomForest`, penalised splines instead of GAM, and permutation importance + partial dependence instead of SHAP.

* **Dashboard Testing:** The full Streamlit dashboard was exercised via an automated smoke test (`src/test_dashboard_smoke.py`) covering all data, forecast, and inventory functions; verify visual rendering locally when launching Streamlit.

## Key Cautions & Domain Assumptions

* **Inventory & Opening Stock:** Opening stock is unknown, so availability is never assumed zero or fabricated. Calculating actual shortage or excess requires entering a verified on-hand quantity in the dashboard.

* **Observed vs. Unconstrained Demand:** `Sold Qty` reflects observed historical sales, not unconstrained demand (stockouts are not directly observed).

* **Price & Weather Associations:** MRP is a list price; calculated price "elasticities" represent statistical associations rather than strict causal effects. Weather's association with demand is largely seasonal and provides only a modest, horizon-dependent forecasting gain.

* **Forecast Origins:** The dataset ends on `2026-08-31`. Forecasts starting `2026-09-01` or later are true future projections; selecting earlier dates runs historical back-tests compared against actuals.
