#!/usr/bin/env bash
# Full reproducible pipeline (CPU only, ~2 h). The Excel path is set in src/config.py (DATA = ...).
set -e
cd "$(dirname "$0")"
if   [ -x "../venv/Scripts/python.exe" ]; then PY="../venv/Scripts/python.exe"
elif [ -x "../venv/bin/python" ];         then PY="../venv/bin/python"
elif command -v python  >/dev/null 2>&1; then PY="python"
elif command -v python3 >/dev/null 2>&1; then PY="python3"
elif command -v py      >/dev/null 2>&1; then PY="py"
else echo "ERROR: Python not found. Create the venv first: py -m venv venv"; exit 1; fi
echo "Using: $PY  ($($PY --version 2>&1))"
$PY - <<'PYEOF'
import sys; from config import DATA
if not DATA.exists(): print(f"ERROR: Excel file not found: {DATA}\nEdit DATA in src/config.py"); sys.exit(1)
print("Data file OK:", DATA)
PYEOF
STEPS=(
  "data_cleaning.py" "phase1_inspect.py" "negative_sales_analysis.py" "inventory_calculation.py" "eda.py"
  "precipitation_analysis.py" "calendar_and_eda_plots.py" "statistical_analysis.py" "hierarchical_regression.py" "nonlinear_weather.py" "price_demand_analysis.py"
  "feature_engineering.py" "demand_model.py" "price_model.py"
  "price_representation.py" "price_model_detrended.py"
  "forecasting.py train" "forecasting.py backtest"
  "weather_ablation.py" "demand_price_mode.py" "price_mode_analysis.py"
  "feature_selection.py" "model_evaluation.py breakdown rolling ablation" "explainability.py" "explain_price_modes.py"
  "batch_forecast.py" "batch_forecast_dt.py" "price_representation_report.py" "report_builder.py"
)
TOTAL=${#STEPS[@]}; N=0; START=$(date +%s)
for s in "${STEPS[@]}"; do
  N=$((N+1)); T0=$(date +%s); echo; echo "=== [$N/$TOTAL] $s ==="
  if ! $PY $s; then echo; echo "FAILED at step $N/$TOTAL: $s"; exit 1; fi
  echo "--- done in $(( $(date +%s) - T0 )) s"
done
echo; echo "ALL STEPS DONE in $(( ($(date +%s) - START) / 60 )) min"; echo "Run the dashboard with:  $PY -m streamlit run dashboard.py"
