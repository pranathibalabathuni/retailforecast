import os
from pathlib import Path
OUT=Path(os.environ.get('RETAIL_OUT',Path(__file__).resolve().parents[1]/'outputs')); OUT.mkdir(parents=True,exist_ok=True); (OUT/'figs').mkdir(exist_ok=True); (OUT/'models').mkdir(exist_ok=True)
O=str(OUT)+'/'
DATA=Path(os.environ.get('RETAIL_DATA',Path(__file__).resolve().parents[1]/'data'/'Consolidated Data (2024-26).xlsx'))
