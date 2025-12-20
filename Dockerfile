FROM apache/airflow:2.9.0

# เปลี่ยนมาใช้ user root ชั่วคราวเพื่อติดตั้งของ
USER root

# ติดตั้ง Library เพิ่มเติม (เช่น git หรือ build-essential ถ้าจำเป็น)
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    build-essential \
    && apt-get autoremove -yqq --purge \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# ก๊อปปี้ไฟล์ requirements.txt เข้าไปใน Image
COPY requirements.txt /requirements.txt

# สลับกลับมาเป็น user airflow เพื่อติดตั้ง Python Library (ตามที่ Airflow แนะนำ)
USER airflow

# สั่งติดตั้ง Library จาก requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt