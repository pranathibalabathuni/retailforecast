"""Cleaning layer. Raw Excel is never modified. Produces: daily weather table (one row per date, de-duplicated columns),
item categories (keyword-based, an ASSUMPTION), and flags. Negatives are kept in the data; they are excluded only from the demand TARGET."""
import pandas as pd, numpy as np
from data_loader import load_raw
from config import O
OUT=O
WMAP={'Avg Temp (°C)':'temp_avg','Max Temp (°C)':'temp_max','Min Temp (°C)':'temp_min','Humidity (%)':'humidity','Precipitation (mm)':'precip',
      'Cloud Cover (%)':'cloud','Sun Hours':'sun_hours','Wind Speed (km/h)':'wind','Pressure (hPa)':'pressure','Visibility (km)':'visibility',
      'UV Index':'uv','Dew Point (°C)':'dew_point','Feels Like (°C)':'feels_like'}
# dropped on purpose: Temperature (=Max Temp), UV Index.1 (=UV Index), Total Snow + all 'Chance of ...' (constant 0),
# Heat Index/Wind Chill (r>0.95 with Feels Like/Avg Temp), Wind Gust (r=0.96 with Wind Speed), Wind Degree/Direction/Weather Code (categorical; kept only for description)
CATS={'leafy':['SPINACH','AMARANTHUS','CORIANDER','METHI','MINT','LETTUCE','POKCHOY','CHINESE CABBAGE'],
 'gourd':['GOURD','PUMPKIN','DRUMSTICK'],'fruit':['MANGO','PAPAYA','DRAGON','LEMON'],
 'mushroom':['MUSHROOM'],'exotic_veg':['BROCCOLI','BABY CORN','CHERRY','COLOUR','COLOR','RED CABBAGE','ICEBERG','ASPARAGUS','ZUCCHINI','SWEET CORN','CAPSICUM'],
 'root_tuber':['POTATO','CARROT','BEETROOT','RADISH','ONION','SWEET POTATO'],
 'legume':['BEANS','PEAS'],'fruiting_veg':['TOMATO','BRINJAL','LADY FINGER','CUCUMBER','CHILLI']}
def category(name):
    for c,keys in CATS.items():
        if any(k in name for k in keys): return c
    return 'other_veg'
def daily_weather(df):
    w=df.drop_duplicates('Date').set_index('Date').sort_index()[list(WMAP)].rename(columns=WMAP)
    w=w.reindex(pd.date_range(w.index.min(),w.index.max()))
    assert w.isna().sum().sum()==0
    return w
def season(m): return np.select([m.isin([12,1,2]),m.isin([3,4,5]),m.isin([6,7,8,9])],['winter','summer','monsoon'],'post_monsoon')
def build():
    df=load_raw().sort_values(['Store','Item Name','Date']).reset_index(drop=True)
    df['category']=df['Item Name'].map(category)
    df['series']=df['Store']+' | '+df['Item Name']
    w=daily_weather(df)
    df.to_pickle(OUT+'clean.pkl'); w.to_pickle(OUT+'weather_daily.pkl'); return df,w
if __name__=='__main__':
    df,w=build(); print(df.groupby('category')['Item Name'].unique().apply(list).to_dict()); print(w.shape)
    print(w.corr().round(2).loc[['temp_avg','humidity','precip']].T.to_string())
