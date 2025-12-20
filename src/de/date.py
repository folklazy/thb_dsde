import pandas as pd
import holidays
from src.de.utils.gcp_connector import PROJECT_ID, DATASET_ID

def load_calendar():
    print("📅 [Dim] Generating Calendar Data...")
    
    # 1. เจนเผื่ออนาคตยาวๆ
    dates = pd.date_range(start="2015-01-01", end="2030-12-31")
    
    th_holidays = holidays.Thailand()
    us_holidays = holidays.US()
    
    data = []
    for dt in dates:
        data.append({
            'record_date': dt.date(),
            'day_of_week': dt.dayofweek, # 0=Mon, 6=Sun
            'month': dt.month,
            'year': dt.year,
            'day_of_month': dt.day,
            'is_holiday_th': 1 if dt in th_holidays else 0,
            'is_holiday_us': 1 if dt in us_holidays else 0,
            'is_weekend': 1 if dt.dayofweek >= 5 else 0
        })
    
    df = pd.DataFrame(data)
    df['record_date'] = pd.to_datetime(df['record_date'])
    
    # 2. Save to BigQuery (Table: dim_calendar)
    table_name = f"{DATASET_ID}.dim_calendar"
    
    print(f"   -> Uploading {len(df)} rows to {table_name}...")
    df.to_gbq(
        destination_table=table_name, 
        project_id=PROJECT_ID, 
        if_exists='replace' # สร้างใหม่ทับของเดิมเสมอ
    )
    print(f"✅ Calendar Saved to BigQuery!")

if __name__ == "__main__":
    load_calendar()