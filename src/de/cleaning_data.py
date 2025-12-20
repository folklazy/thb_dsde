import pandas as pd
from src.de.utils.gcp_connector import PROJECT_ID, DATASET_ID

def run_cleaning():
    print("⏳ [Silver] Cleaning Data in BigQuery...")
    
    # 1. Load Raw Data from BigQuery
    # อ่านจากตาราง Bronze ที่เราเพิ่งเอาขึ้นไป
    bronze_table = f"{PROJECT_ID}.{DATASET_ID}.fx_bronze_raw_load"
    query = f"SELECT * FROM `{bronze_table}` ORDER BY record_date"
    
    try:
        df = pd.read_gbq(query, project_id=PROJECT_ID)
    except Exception as e:
        print(f"❌ Error reading from BigQuery: {e}")
        return

    # 2. Data Cleaning & Transformation
    df['record_date'] = pd.to_datetime(df['record_date'])
    df = df.set_index('record_date')
    
    # Forward Fill (ถมค่าวันหยุดด้วยราคาล่าสุด)
    df_clean = df.fillna(method='ffill')
    
    # ลบแถวแรกๆ ที่ยังว่างอยู่
    df_clean = df_clean.dropna()
    
    # Rename Columns (ตัด suffix _raw, _close ออก ให้เป็นชื่อมาตรฐาน)
    rename_map = {
        'thb_usd_close': 'thb_usd',
        'gold_close': 'gold',
        'oil_close': 'oil',
        'bond_yield_raw': 'bond_yield',
        'dxy_raw': 'dxy',
        'sp500_raw': 'sp500',
        'set_index_raw': 'set_index'
    }
    # เช็คก่อนเปลี่ยนชื่อ (เผื่อชื่อไม่ตรง)
    cols_to_rename = {k: v for k, v in rename_map.items() if k in df_clean.columns}
    df_clean = df_clean.rename(columns=cols_to_rename)

    # 3. Load to Silver Layer (Table: fx_silver_clean_base)
    silver_table = f"{DATASET_ID}.fx_silver_clean_base"
    df_clean = df_clean.reset_index()
    
    print(f"   -> Uploading {len(df_clean)} rows to {silver_table}...")
    df_clean.to_gbq(
        destination_table=silver_table, 
        project_id=PROJECT_ID, 
        if_exists='replace' # ทับของเดิม (เพื่อให้ข้อมูล Clean ทั้งชุดเสมอ)
    )
    print(f"✅ Clean Data Saved to BigQuery!")

if __name__ == "__main__":
    run_cleaning()