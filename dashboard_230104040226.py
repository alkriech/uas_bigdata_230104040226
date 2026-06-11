# =========================================
# DASHBOARD STREAMLIT - SMART CAMPUS
# =========================================

import streamlit as st
from pyspark.sql import SparkSession
import plotly.express as px
from sklearn.linear_model import LinearRegression
import os

# ============================
# DYNAMIC PATH CONFIG
# ============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

st.set_page_config(page_title="Smart Campus Dashboard", layout="wide")

st.title("🏫 Smart Campus Attendance Analytics")

# ============================
# INIT SPARK
# ============================

@st.cache_resource
def get_spark():
    return SparkSession.builder.appName("Dashboard_App").getOrCreate()

spark = get_spark()

# ============================
# LOAD PARQUET
# ============================

def load_parquet(folder_name):
    path = os.path.join(OUTPUT_DIR, folder_name)

    if not os.path.exists(path):
        st.error(f"⚠️ Folder '{folder_name}' tidak ditemukan. Jalankan main script terlebih dahulu.")
        st.stop()

    return spark.read.parquet(path).toPandas()

try:
    pdf = load_parquet("attendance_total")
    pdf_time = load_parquet("attendance_time")
    pdf_ml = load_parquet("ml_attendance")

except Exception as e:
    st.error(f"Gagal memuat data: {e}")
    st.stop()

# ============================
# SIDEBAR FILTER
# ============================

buildings = pdf["building"].unique()

selected_building = st.sidebar.selectbox(
    "Pilih Gedung",
    buildings
)

filtered_pdf = pdf[pdf["building"] == selected_building]

# ============================
# KPI METRICS
# ============================

st.subheader("📊 Key Performance Indicators")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Total Mahasiswa (All Buildings)",
        int(pdf["total_attendance"].sum())
    )

with col2:
    st.metric(
        f"Total Mahasiswa di {selected_building}",
        int(filtered_pdf["total_attendance"].sum())
    )

# ============================
# VISUALIZATION
# ============================

st.markdown("---")

c1, c2 = st.columns(2)

with c1:
    st.subheader("📈 Campus Attendance Trend")

    pdf_time["start_time"] = pdf_time["window"].apply(
        lambda x: x[0] if isinstance(x, tuple) else x.start
    )

    fig_line = px.line(
        pdf_time,
        x="start_time",
        y="total_attendance",
        color="building"
    )

    st.plotly_chart(fig_line, use_container_width=True)

# ============================
# AI PREDICTION
# ============================

with c2:
    st.subheader("🤖 AI Attendance Prediction")

    X = pdf_ml[["hour"]]
    y = pdf_ml["attendance_count"]

    model = LinearRegression()
    model.fit(X, y)

    hour_input = st.slider(
        "Prediksi Jumlah Mahasiswa Pada Jam",
        0,
        23,
        12
    )

    pred = model.predict([[hour_input]])

    st.success(
        f"Prediksi jumlah mahasiswa pada jam {hour_input}:00 adalah {int(pred[0])} mahasiswa"
    )