import pandas as pd
import ta
import numpy as np
# [FIX] เปลี่ยนจาก db_connector เป็น gcp_connector
from src.de.utils.gcp_connector import PROJECT_ID, DATASET_ID

def build_feature_data():
    print("🧠 [Gold] Starting Feature Engineering on BigQuery...")

    # --- 1. Load Data & Merge (ใช้ SQL Join บน Cloud เร็วกว่า) ---
    # ดึงจาก Silver (ราคา) + Calendar (วันหยุด)
    silver_table = f"{PROJECT_ID}.{DATASET_ID}.fx_silver_clean_base"
    calendar_table = f"{PROJECT_ID}.{DATASET_ID}.dim_calendar"
    
    query = f"""
        SELECT t1.*, 
               t2.day_of_week, t2.month, t2.is_holiday_th, t2.is_holiday_us
        FROM `{silver_table}` t1
        LEFT JOIN `{calendar_table}` t2
        ON t1.record_date = t2.record_date
        ORDER BY t1.record_date ASC
    """
    
    try:
        # [FIX] ใช้ read_gbq แทน read_sql
        df = pd.read_gbq(query, project_id=PROJECT_ID)
        df['record_date'] = pd.to_datetime(df['record_date'])
    except Exception as e:
        print(f"❌ Error loading data from BigQuery: {e}")
        return

    df = df.set_index('record_date')

    # --- 3. Feature Engineering (Logic เดิมเป๊ะ) ---
    
    # 3.1 Volatility
    df['volatility_5'] = df['thb_usd'].rolling(window=5).std()
    df['volatility_20'] = df['thb_usd'].rolling(window=20).std()
    
    # 3.2 Ratios
    df['gold_oil_ratio'] = df['gold'] / df['oil']
    df['bond_dxy_ratio'] = df['bond_yield'] / df['dxy']
    
    # 3.3 Technical Indicators
    df['sma_50'] = ta.trend.sma_indicator(df['thb_usd'], window=50)
    df['dist_sma20'] = (df['thb_usd'] - df['sma_50']) / df['sma_50']
    
    df['rsi'] = ta.momentum.rsi(df['thb_usd'], window=14)
    df['macd'] = ta.trend.macd(df['thb_usd'])
    df['pct_change'] = df['thb_usd'].pct_change()

    # 3.4 Target
    df['target_diff'] = df['thb_usd'].diff()
    
    # 3.5 Lag Features
    df['lag_1'] = df['thb_usd'].shift(1)
    df['lag_7'] = df['thb_usd'].shift(7)

    # --- 4. Shift Features (ป้องกัน Leakage) ---
    features_to_shift = [
        'gold', 'oil', 'bond_yield', 'dxy', 'sp500', 'set_index',
        'rsi', 'macd', 'pct_change', 'sma_50',
        'volatility_5', 'volatility_20',
        'gold_oil_ratio', 'bond_dxy_ratio', 'dist_sma20'
    ]
    
    for col in features_to_shift:
        if col in df.columns:
            df[col] = df[col].shift(1)
        else:
            print(f"⚠️ Warning: Feature '{col}' not found. Skipping shift.")

    # Clean Data
    df = df.dropna()
    
    # จัดการ Data Type
    cat_cols = ['month', 'day_of_week', 'is_holiday_th', 'is_holiday_us']
    for c in cat_cols:
        if c in df.columns:
            df[c] = df[c].astype(str)

    # --- 5. Save to Gold Table (BigQuery) ---
    # ตั้งชื่อตารางใหม่ให้เป็นมาตรฐาน (fx_gold_model_features)
    gold_table_id = f"{DATASET_ID}.fx_gold_model_features"
    
    df = df.reset_index()
    print(f"   -> Uploading {len(df)} rows to {gold_table_id}...")
    
    try:
        # [FIX] ใช้ to_gbq แทน to_sql
        df.to_gbq(
            destination_table=gold_table_id, 
            project_id=PROJECT_ID, 
            if_exists='replace'
        )
        print(f"✅ [Gold] Features Saved to BigQuery Success!")
    except Exception as e:
        print(f"❌ Error saving to BigQuery: {e}")

if __name__ == "__main__":
    build_feature_data()