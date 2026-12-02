# Weather-aware retail price, demand and inventory forecasting

Built on `Consolidated Data (2024-26).xlsx` (161,587 rows, 6 stores, 61 items, 2024-01-01 to 2026-08-31).
**Read `Research_Report.docx` first** - it states what was run, the results, and the limitations.

## What is in here
| Path | Content |
|---|---|
| `src/` | all Python modules (data_loader, data_cleaning, inventory_calculation, negative_sales_analysis, eda, statistical_analysis, hierarchical_regression, nonlinear_weather, feature_engineering, feature_selection, price_demand_analysis, price_model, demand_model, weather_ablation, model_evaluation, explainability, forecasting, scenario_analysis, inventory_recommendations, dashboard, report_builder, optional_backends, tests) |
| `outputs/models/` | trained models (joblib) - demand (HistGB-Poisson, RandomForest, Ridge-ARX, planned-price and weather-scenario variants) and price (HistGB, RandomForest, Ridge-ARX) for horizons 1/7/14/30 |
| `outputs/*.csv, *.xlsx, figs/` | every result table and figure used in the report |
| `outputs/Research_Report.docx` | academic report (25 sections + EDA + precipitation sections) |
| `outputs/EDA_Report.docx`, `Statistical_Weather_Analysis_Report.docx` (incl. precipitation), `PriceDemand_Relationship_Report.docx`, `Model_Comparison_Report.docx` | the separate reports listed in the project specification |
| `outputs/Processed_Dataset_Inventory.xlsx` | full processed dataset, inventory columns, continuous daily calendar, negative-sales sheet |
| `outputs/forecast_export_all_active_series_30d.csv/.xlsx`, `inventory_recommendations_all_active_series_7d.csv` | forecast and inventory exports for the 253 active store-item series (origin 2026-08-31) |
| `outputs/precip_*.csv`, `figs/precipitation_analysis.png` | dedicated precipitation analysis |

## Run
```
pip install -r requirements.txt
export RETAIL_DATA="/path/to/Consolidated Data (2024-26).xlsx"   # default: data/Consolidated Data (2024-26).xlsx
cd src && ./run_pipeline.sh            # re-creates everything (1-1.5 h on one CPU)
streamlit run dashboard.py             # uses saved models; nothing is retrained on start-up
python test_pipeline.py                # leakage / sanity tests
```
The saved `outputs/` already contain the results, so you can run the dashboard without re-running the pipeline.

## Honest status
* Run and verified here: data inspection, negative-sales investigation, inventory-movement tracking, EDA, weather statistics (correlations, FDR, hierarchical regressions with clustered errors, spline/threshold analysis), price-demand analysis, leak-safe features (with a future-corruption unit test), demand and price models (RandomForest, histogram gradient boosting, ridge ARX, baselines incl. Croston-SBA), tuning, ablation A-D, rolling-origin validation, conformal intervals, integrated forecast + back-test, scenarios, inventory logic, report.
* **NOT run (libraries were not installed for the reported results):** SARIMA/SARIMAX, XGBoost, LightGBM, CatBoost, stacked LSTM, SHAP, pygam. Code for these is in `src/optional_backends.py` and is untested. Substitutions: scikit-learn HistGradientBoosting/RandomForest, penalised splines instead of GAM, permutation importance + partial dependence instead of SHAP.
* The Streamlit dashboard was exercised only through a stub (`src/test_dashboard_smoke.py`) that runs all its data/forecast/inventory code; it has not been rendered in real Streamlit.


## Price representation (Actual Price vs Positive Adjusted Detrended Price)
The whole system supports two selectable price representations. In the dashboard sidebar use **Select Price Representation**: *Actual Price*, *Positive Adjusted Detrended Price* or *Compare both side by side*. The choice drives price history/detrending charts, weather-price statistics, price-demand analysis, price forecasts, demand forecasts, scenarios, explainability tables, the integrated forecast table and downloads. Nothing is retrained when you switch.

* **Definition.** Raw detrended = actual MRP - trend forecast made at the forecast origin. Positive adjusted detrended price P = raw detrended + c, with c = max(0, 0.01 - minimum TRAINING raw detrended price), computed per store-item series from training rows only and then frozen (`outputs/price_adjustment_constants.csv`; series with no training data use the item-level, then global, training minimum). Validation/test/forecast data are never shifted independently, so a few held-out values can still be <= 0: they are counted and flagged, never clipped.
* **Trend.** Causal (uses prices up to the origin only), method chosen by chronological validation among rolling mean 90d, linear 90d/180d and damped Holt (`outputs/trend_method_selection.csv`, `price_trend_config.json`). Extrapolated linearly (damped for Holt) over the horizon. STL was not used (statsmodels was not used).
* **Reconstruction.** detrended_hat = P_hat - c; actual MRP_hat = trend forecast + detrended_hat. Reconstructed prices <= 0 are flagged (column `Flag`), not replaced. Revenue and business-facing prices always use reconstructed ACTUAL rupees. P is an analytical representation, never the market price.
* **Models.** Both pipelines are trained, tuned and evaluated independently on the same chronological split: price (RandomForest, HistGradientBoosting, Ridge-ARX, baselines) and demand (HistGB-Poisson with actual-price features, or detrended features with/without separate trend features). Sold Qty is always the demand target.
* **Saved artefacts.** `price_representation_dataset.csv` (actual MRP, causal trend, raw detrended, constant, positive adjusted price, split), `price_trend_config.json`, `price_adjustment_constants.csv`, models `outputs/models/price_dt_*`, `demand_dt_*`, per-mode forecast exports `forecast_export_all_active_series_30d_actual|detrended.csv/.xlsx`. To process newly arrived data, append rows to the raw file, re-run `data_cleaning.py` and use `price_representation.apply_frozen`, which re-uses the saved constants.
* **Comparison.** `outputs/Price_Representation_Comparison_Report.docx` and `price_representation_report_table.csv` (price MAE/RMSE/WAPE/bias, demand MAE/RMSE/WAPE, weather contribution, price-demand relationship, store- and item-level), with paired significance tests (`demand_representation_paired_tests.csv`). Detrending is NOT assumed to help; read the report for the measured results.
* **Limits.** Weather scenarios (hot/rainy/dry) exist in Actual mode only. In detrended mode price scenarios multiply P (as specified), so a +x% move in P is not +x% in MRP (implied MRP change is shown). SARIMA/SARIMAX/XGBoost/CatBoost/LightGBM/LSTM were not run for either representation.

## Key cautions
* Opening stock is unknown: availability is never assumed zero or fabricated. Shortage/excess needs a verified on-hand quantity entered in the dashboard.
* Sold Qty is observed sales, not unconstrained demand. MRP is a list price; price "elasticities" are associations, not causal.
* Weather association with demand is largely seasonal; weather adds only a small, horizon-dependent forecasting gain.
* Dataset ends 2026-08-31, so "future" forecasts start 2026-09-01; earlier start dates in the dashboard are back-tests compared with actuals.
