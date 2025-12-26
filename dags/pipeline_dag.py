from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator # [เพิ่ม] สำหรับรัน script train
from airflow.utils.dates import days_ago
from datetime import timedelta
import sys
import os

# เพิ่ม Path ให้ Airflow หาไฟล์ src เจอ
sys.path.append('/opt/airflow/plugins')

# Import ฟังก์ชันจากไฟล์ที่เราเขียนไว้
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
    'fx_data_pipeline_only',            
    default_args=default_args,
    description='ETL Pipeline: Bronze -> Silver -> Gold -> AI Training & Prediction',
    schedule_interval='0 22 * * 1-5',   # รันทุกวันทำการ
    start_date=days_ago(1),
    catchup=False,
    tags=['fx', 'etl', 'data-engineering', 'ai-prediction'],
) as dag:

    # --- Task 1: Ingest Raw Data (Bronze) ---
    t1_ingest = PythonOperator(
        task_id='ingest_raw_data',
        python_callable=load_raw_data
    )

    # --- Task 1.1: Create Calendar (Dim) ---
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

    # --- Task 4: AI Training ---
    t4_train_predict = BashOperator(
        task_id='train_and_predict_model',
        # [THE REAL PRO FIX] 
        # เรา export ตัวแปรใส่เข้าไปในคำสั่งเลย เพื่อความชัวร์ 1,000%
        # ไม่ว่า environment จะถูก reset หรือไม่ บรรทัดนี้จะกู้มันกลับมา
        bash_command="""
            export PYTHONPATH=$PYTHONPATH:/opt/airflow/plugins && 
            export GOOGLE_APPLICATION_CREDENTIALS=/opt/airflow/gcp_key.json && 
            python /opt/airflow/plugins/src/ds/models/train_tft.py
        """
    )

    # --- กำหนดลำดับการทำงาน (Dependencies) ---
    # 1. Ingest & Calendar เสร็จก่อน
    # 2. ทำ Clean
    # 3. ทำ Feature
    # 4. สุดท้ายทำการ Train Model และทำนายผล
    
    [t1_ingest, t1_calendar] >> t2_clean >> t3_features >> t4_train_predict