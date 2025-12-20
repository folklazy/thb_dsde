from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago
from datetime import timedelta
import sys
import os

# เพิ่ม Path ให้ Airflow หาไฟล์ src เจอ
sys.path.append('/opt/airflow/plugins')

# Import ฟังก์ชันจากไฟล์ที่เราเขียนไว้
# (ตรวจสอบให้แน่ใจว่าชื่อไฟล์และฟังก์ชันตรงกัน)
from src.de.raw_data import load_raw_data          # Task 1: Bronze
from src.de.date import load_calendar              # Task 1.1: Calendar Dim
from src.de.cleaning_data import run_cleaning      # Task 2: Silver
from src.ds.feature_data import build_feature_data # Task 3: Gold

# ตั้งค่า Default Arguments
default_args = {
    'owner': 'folk',
    'depends_on_past': False,
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# สร้าง DAG
with DAG(
    'fx_data_pipeline_only',            # เปลี่ยนชื่อ DAG ให้สื่อความหมาย
    default_args=default_args,
    description='ETL Pipeline: Bronze -> Silver -> Gold (No Training)',
    schedule_interval='0 22 * * 1-5',   # รันทุกวันทำการ เวลา 04:00 น. (ไทย)
    start_date=days_ago(1),
    catchup=False,
    tags=['fx', 'etl', 'data-engineering'],
) as dag:

    # --- Task 1: Ingest Raw Data (Bronze) ---
    t1_ingest = PythonOperator(
        task_id='ingest_raw_data',
        python_callable=load_raw_data
    )

    # --- Task 1.1: Create Calendar (Dim) ---
    # (รันคู่ขนานไปกับ Ingest ได้เลย เพราะไม่เกี่ยวข้องกัน)
    t1_calendar = PythonOperator(
        task_id='load_calendar_dim',
        python_callable=load_calendar
    )

    # --- Task 2: Clean Data (Silver) ---
    t2_clean = PythonOperator(
        task_id='clean_silver_data',
        python_callable=run_cleaning
    )

    # --- Task 3: Feature Engineering (Gold) ---
    t3_features = PythonOperator(
        task_id='build_gold_features',
        python_callable=build_feature_data
    )

    # --- กำหนดลำดับการทำงาน (Dependencies) ---
    
    # 1. รัน Ingest และ Calendar พร้อมกัน (หรือก่อนหลังก็ได้ แต่ต้องเสร็จก่อน Clean)
    #    Ingest --> Clean
    #    Calendar -> Clean (เพราะ Silver อาจจะยังไม่ใช้ Calendar แต่ Gold ต้องใช้)
    #    แต่เพื่อให้ชัวร์ว่าข้อมูลพร้อมที่สุด เราจะให้ทั้งคู่เสร็จก่อนเริ่ม Process ถัดไป
    
    [t1_ingest, t1_calendar] >> t2_clean >> t3_features