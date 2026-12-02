"""Load the original Excel (never modified) and cache a copy."""
import logging
import pandas as pd
from pathlib import Path
from config import DATA, O

log = logging.getLogger(__name__)
RAW = Path(DATA)
CACHE = Path(O) / 'raw.pkl'


def load_raw(path=RAW, use_cache=True) -> pd.DataFrame:
    if use_cache and CACHE.exists():
        try:
            return pd.read_pickle(CACHE)
        except Exception as exc:
            log.warning('cache unreadable (%s); reading Excel again', exc)
    df = pd.read_excel(path, sheet_name=0)
    df['Date'] = pd.to_datetime(df['Date'])
    df.to_pickle(CACHE)
    log.info('loaded %s rows', len(df))
    return df