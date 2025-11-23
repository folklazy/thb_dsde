import yfinance as yf
import pandas as pd
import holidays
from src.database import get_engine

# --- Part 1: Market Data ---
TICKERS = {
    'THB=X': 'thb_usd',
    'GC=F': 'gold',
    'BZ=F': 'oil',
    '^TNX': 'bond_yield',
    'DX-Y.NYB': 'dxy',
    '^GSPC': 'sp500',
    '^SET.BK': 'set_index'
}

def sync_market_data():
    print("📥 Fetching Market Data from Yahoo...")
    df = yf.download(list(TICKERS.keys()), start="2015-01-01")['Close']
    
    # Clean Data
    df = df.rename(columns=TICKERS)
    df.index.name = 'record_date'
    df = df.reset_index()
    df = df.fillna(method='ffill') # ถมข้อมูลวันหยุดด้วยค่าเดิม
    df = df.dropna()

    # Load to DB
    engine = get_engine()
    if engine:
        df.to_sql('raw_market_data', engine, if_exists='replace', index=False)
        print(f"✅ Market Data Synced! ({len(df)} rows)")

# --- Part 2: Calendar Data (Past + Future) ---
def sync_calendar_data():
    print("📅 Generating Calendar Data...")
    # เจนเผื่ออนาคตไปถึงปี 2026
    dates = pd.date_range(start="2015-01-01", end="2026-12-31")
    
    th_holidays = holidays.Thailand()
    us_holidays = holidays.US()
    
    data = []
    for dt in dates:
        data.append({
            'calendar_date': dt.date(),
            'day_of_week': dt.dayofweek, # 0=Mon, 6=Sun
            'month': dt.month,
            'day_of_month': dt.day,
            'is_holiday_th': 1 if dt in th_holidays else 0,
            'is_holiday_us': 1 if dt in us_holidays else 0,
            'is_weekend': 1 if dt.dayofweek >= 5 else 0
        })
    
    df_cal = pd.DataFrame(data)
    
    # Load to DB
    engine = get_engine()
    if engine:
        df_cal.to_sql('calendar_features', engine, if_exists='replace', index=False)
        print(f"✅ Calendar Data Synced! ({len(df_cal)} days)")

if __name__ == "__main__":
    sync_market_data()
    sync_calendar_data()