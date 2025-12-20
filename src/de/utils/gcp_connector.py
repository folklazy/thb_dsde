import os
from google.cloud import storage
from google.cloud import bigquery
from google.oauth2 import service_account

# --- ⚙️ CONFIGURATION ---
# เปลี่ยนค่าตรงนี้ให้ตรงกับของจริงของคุณ
KEY_PATH = 'gcp_key.json'                # ชื่อไฟล์กุญแจ (ต้องวางไว้ที่ root folder)
PROJECT_ID = 'serene-bongo-479402-h4'    # Project ID ของคุณ
BUCKET_NAME = 'data-clean-fe'     # ชื่อ Bucket ที่เพิ่งสร้างเสร็จ
DATASET_ID = 'data_warehouse'              # ชื่อ Dataset ที่เพิ่งสร้างในข้อ 1

# Set Environment Variable สำหรับ pandas-gbq
os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = KEY_PATH

def get_gcs_client():
    """เชื่อมต่อ Data Lake (Cloud Storage)"""
    credentials = service_account.Credentials.from_service_account_file(KEY_PATH)
    return storage.Client(credentials=credentials, project=PROJECT_ID)

def get_bq_client():
    """เชื่อมต่อ Data Warehouse (BigQuery)"""
    credentials = service_account.Credentials.from_service_account_file(KEY_PATH)
    return bigquery.Client(credentials=credentials, project=PROJECT_ID)