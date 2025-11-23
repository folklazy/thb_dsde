import pandas as pd
import ta # <--- เปลี่ยนมาใช้ library นี้แทน
from src.database import get_engine

def load_training_data():
    engine = get_engine()
    if not engine: return None
    
    print("⚙️ Loading & Processing Data...")
    
    # 1. SQL Join: เอา Market Data + Calendar Data มารวมกัน
    query = """
    SELECT 
        m.*, 
        c.day_of_week, c.month, c.is_holiday_th, c.is_holiday_us 
    FROM raw_market_data m
    LEFT JOIN calendar_features c ON m.record_date = c.calendar_date
    ORDER BY m.record_date ASC
    """
    df = pd.read_sql(query, engine, parse_dates=['record_date'])
    df = df.set_index('record_date')
    
    # 2. Technical Indicators (ใช้ library 'ta')
    # RSI
    df['rsi'] = ta.momentum.rsi(df['thb_usd'], window=14)
    
    # MACD (เอาเส้น MACD Line)
    df['macd'] = ta.trend.macd(df['thb_usd'])
    
    # Moving Averages
    df['sma_50'] = ta.trend.sma_indicator(df['thb_usd'], window=50)
    df['sma_200'] = ta.trend.sma_indicator(df['thb_usd'], window=200)
    
    # Returns (Stationary Feature)
    df['pct_change'] = df['thb_usd'].pct_change()
    
    # 3. Create Lag Features (อดีต)
    df['lag_1'] = df['thb_usd'].shift(1)
    df['lag_7'] = df['thb_usd'].shift(7)
    
    # 4. Clean NaNs (แถวแรกๆ จะเป็น Null จากการทำ Lag/SMA)
    df = df.dropna()
    
    print(f"✅ Data Ready: {df.shape} rows")
    return df

if __name__ == "__main__":
    df = load_training_data()
    print(df.tail())