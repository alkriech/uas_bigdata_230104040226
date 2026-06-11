# =========================================
# MAIN UAS BIG DATA - SMART CAMPUS
# =========================================

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, window, sum as _sum, hour
import random
from datetime import datetime, timedelta
import os
import shutil

# Absolute Path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# ============================
# INIT SPARK
# ============================

spark = SparkSession.builder \
    .appName("Campus_Attendance_Analytics") \
    .config("spark.sql.parquet.compression.codec", "snappy") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

print("🚀 Spark Ready - Memulai Pemrosesan Data Kehadiran Mahasiswa...")

# ============================
# PREPARE OUTPUT FOLDER
# ============================

if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================
# GENERATE DUMMY DATA
# ============================

buildings = [
    "Fakultas Sains dan Teknologi",
    "Perpustakaan",
    "Auditorium"
]

start_time = datetime(2026, 1, 1, 7, 0)

sensor_data = []

for i in range(100):
    for building in buildings:
        sensor_data.append((
            start_time + timedelta(minutes=i),
            building,
            random.randint(20, 300)
        ))

sensor_df = spark.createDataFrame(
    sensor_data,
    ["timestamp", "building", "attendance_count"]
)

# ============================
# PROCESSING LOGIC
# ============================

# 1. Total mahasiswa per gedung
attendance_total_df = sensor_df.groupBy("building") \
    .agg(_sum("attendance_count").alias("total_attendance"))

# 2. Tren kehadiran tiap 20 menit
attendance_time_df = sensor_df.groupBy(
    window(col("timestamp"), "20 minutes"),
    "building"
).agg(_sum("attendance_count").alias("total_attendance"))

# 3. Dataset AI berdasarkan jam
ml_df = sensor_df.withColumn("hour", hour(col("timestamp")))

# ============================
# SAVE TO PARQUET
# ============================

def save_data(df, folder_name):
    path = os.path.join(OUTPUT_DIR, folder_name)
    print(f"📁 Menyimpan data ke: {path}...")
    df.write.mode("overwrite").parquet(path)

try:
    save_data(attendance_total_df, "attendance_total")
    save_data(attendance_time_df, "attendance_time")
    save_data(ml_df, "ml_attendance")

    print("\n✅ SEMUA DATA BERHASIL DISIMPAN KE FOLDER OUTPUT")

except Exception as e:
    print(f"\n❌ ERROR SAAT MENULIS DATA: {str(e)}")

# ============================
# STOP SPARK
# ============================

spark.stop()

print("🛑 Spark Session Closed. Jalankan Dashboard Streamlit.")