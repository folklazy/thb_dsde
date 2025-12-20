import yfinance as yf
import pandas as pd
from datetime import date, timedelta
from src.de.utils.gcp_connector import get_bq_client, get_gcs_client, PROJECT_ID, DATASET_ID, BUCKET_NAME

# Tickers
TICKERS = {
    'THB=X': 'thb_usd_close',
    'GC=F': 'gold_close',
    'BZ=F': 'oil_close',
    '^TNX': 'bond_yield_raw',
    'DX-Y.NYB': 'dxy_raw',
    '^GSPC': 'sp500_raw',
    '^SET.BK': 'set_index_raw'
}

def get_latest_date_bq():
    """เช็ควันที่ล่าสุดที่มีอยู่ใน BigQuery (Bronze Table)"""
    query = f"SELECT MAX(record_date) as max_date FROM `{PROJECT_ID}.{DATASET_ID}.fx_bronze_raw_load`"
    try:
        df = pd.read_gbq(query, project_id=PROJECT_ID)
        if not df.empty and df['max_date'].iloc[0] is not None:
            return df['max_date'].iloc[0].date()
        return None
    except Exception:
        # กรณีที่ยังไม่มีตาราง (รันครั้งแรก)
        return None

def fetch_yahoo_data(start_date):
    """ดึงข้อมูลโดยระบุวันเริ่มต้น"""
    print(f"   -> Fetching Yahoo Market Data from {start_date}...")
    
    # Yahoo Finance ถ้า start=end จะ error หรือได้ empty, ต้องเผื่อวันปัจจุบันด้วย
    df = yf.download(list(TICKERS.keys()), start=start_date)['Close']
    
    if df.empty:
        return df
        
    df = df.rename(columns=TICKERS)
    df.index.name = 'record_date'
    df = df.reset_index()
    # แปลงเป็น datetime
    df['record_date'] = pd.to_datetime(df['record_date']).dt.date
    
    # กรองให้เหลือเฉพาะวันที่ > start_date จริงๆ (บางที Yahoo ส่งมาเกิน)
    # df = df[df['record_date'] >= start_date] 
    
    return df

def load_raw_data():
    print("🚀 Starting Raw Data Ingestion (Cloud Incremental)...")

    # 1. เช็ควันที่ล่าสุดจาก BigQuery
    latest_date = get_latest_date_bq()
    
    if latest_date:
        start_date = latest_date + timedelta(days=1)
        load_mode = 'append'
        print(f"   🔄 Found existing data up to {latest_date}")
        
        if start_date > date.today():
            print("   ✅ Data is already up to date.")
            return
    else:
        start_date = "2016-01-01"
        load_mode = 'replace'
        print("   🆕 No existing data found. Performing Full Load.")

    # 2. ดึงข้อมูล
    df_raw = fetch_yahoo_data(start_date)
    
    if df_raw.empty:
        print("   ⚠️ No new data available from Yahoo.")
        return

    # --- 3. Save to Data Lake (GCS) ---
    # ตั้งชื่อไฟล์ตามวันที่ดึง (Partitioning by date)
    file_date = date.today().strftime("%Y%m%d")
    file_name = f"raw/market_data_{file_date}.csv"
    
    try:
        client = get_gcs_client()
        bucket = client.bucket(BUCKET_NAME)
        blob = bucket.blob(file_name)
        
        csv_data = df_raw.to_csv(index=False)
        blob.upload_from_string(csv_data, content_type='text/csv')
        print(f"   💾 Uploaded to GCS: gs://{BUCKET_NAME}/{file_name}")
    except Exception as e:
        print(f"❌ GCS Upload Error: {e}")
        return

    # --- 4. Load to Data Warehouse (BigQuery Bronze) ---
    try:
        table_id = f"{DATASET_ID}.fx_bronze_raw_load"
        
        # ถ้าเป็น Incremental เราจะ Append ต่อท้าย
        # ถ้าเป็น First Run เราจะ Replace
        
        df_raw['record_date'] = pd.to_datetime(df_raw['record_date']) # BQ ต้องการ datetime format
        
        df_raw.to_gbq(
            destination_table=table_id,
            project_id=PROJECT_ID,
            if_exists=load_mode
        )
        print(f"   ✅ BigQuery Success! Added {len(df_raw)} rows to {table_id} (Mode: {load_mode}).")
        
    except Exception as e:
        print(f"❌ BigQuery Error: {e}")

if __name__ == "__main__":
    load_raw_data()