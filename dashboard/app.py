import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

# --- Config ---
# [FIXED] แก้ให้ตรงกับ Project ของคุณ
PROJECT_ID = "serene-bongo-479402-h4" 
DATASET_ID = "data_warehouse"     

st.set_page_config(page_title="FX AI Command Center", page_icon="💹", layout="wide")

# --- Function 1: Load Market Data (History) ---
@st.cache_data(ttl=60)
def load_data():
    query = f"""
        SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.fx_gold_model_features`
        ORDER BY record_date DESC
        LIMIT 90
    """
    try:
        df = pd.read_gbq(query, project_id=PROJECT_ID)
        df['record_date'] = pd.to_datetime(df['record_date'])
        return df.sort_values('record_date')
    except:
        return pd.DataFrame()

# --- [เพิ่มใหม่] Function 2: Load AI Predictions ---
@st.cache_data(ttl=60)
def load_predictions():
    # ดึงค่าทำนายล่าสุดจากตาราง fx_predictions
    query = f"""
        SELECT * FROM `{PROJECT_ID}.{DATASET_ID}.fx_predictions`
        ORDER BY record_date DESC
        LIMIT 1
    """
    try:
        df = pd.read_gbq(query, project_id=PROJECT_ID)
        return df
    except:
        return pd.DataFrame()

# --- Main Dashboard ---
df = load_data()
pred_df = load_predictions() # โหลดค่าทำนาย

if not df.empty:
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    current_price = latest['thb_usd']
    
    # --- ส่วน Logic การแสดงผลทำนาย ---
    ai_price = current_price # ค่า Default ถ้ายังไม่มี AI
    source_label = "Waiting for AI..."
    
    if not pred_df.empty:
        # ถ้ามีข้อมูลจาก AI ให้ใช้ค่าจริง
        ai_price = pred_df['predicted_price'].iloc[0]
        source_label = "🤖 AI Model (TFT)"
    else:
        # Fallback: ถ้าตารางว่างเปล่า (AI ยังไม่เคยรัน) ให้ใช้ Logic ง่ายๆ ไปก่อน
        source_label = "⚠️ Rule-Based (Fallback)"
        momentum = 0
        if latest['rsi'] > 70: momentum -= 0.15
        elif latest['rsi'] < 30: momentum += 0.15
        ai_price = current_price + momentum

    diff = ai_price - current_price
    
    # สร้าง Signal คำแนะนำ
    signal = "HOLD"
    color = "off"
    if diff > 0.05: 
        signal = "LONG USD (Expect Up)"
        color = "green"
    elif diff < -0.05: 
        signal = "SHORT USD (Expect Down)"
        color = "red"

    # --- 1. Header & Metrics ---
    st.title("💹 THB/USD AI Command Center")
    st.caption(f"Prediction Source: {source_label}") # โชว์บอกเลยว่าเอาตัวเลขมาจากไหน
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Current Rate", f"{current_price:.2f}", f"{current_price - prev['thb_usd']:.2f}")
    with col2:
        # แสดงค่า AI Price ที่มาจาก BigQuery จริงๆ
        st.metric("AI Prediction (T+1)", f"{ai_price:.2f}", delta=f"{diff:.2f}")
    with col3:
        st.metric("RSI (14)", f"{latest['rsi']:.1f}", delta=None)
    with col4:
        st.markdown(f"### AI Signal")
        st.markdown(f":{color}[**{signal}**]")

    # --- 2. Advanced Charting ---
    col_main, col_side = st.columns([3, 1])

    with col_main:
        st.subheader("📉 Price Action & AI Trend")
        
        fig = go.Figure()
        
        # ราคาจริง
        fig.add_trace(go.Scatter(
            x=df['record_date'], y=df['thb_usd'],
            mode='lines', name='Actual Price',
            line=dict(color='#00F2C3', width=2)
        ))
        
        # [เพิ่มลูกเล่น] จุดทำนาย (ถ้ามี)
        if not pred_df.empty:
            pred_date = pred_df['record_date'].iloc[0]
            fig.add_trace(go.Scatter(
                x=[latest['record_date'], pred_date], 
                y=[current_price, ai_price],
                mode='lines+markers', name='AI Forecast',
                line=dict(color='#FF4B4B', width=2, dash='dot'),
                marker=dict(size=8)
            ))

        fig.update_layout(
            template="plotly_dark",
            height=450,
            xaxis_title="Date",
            yaxis_title="THB/USD",
            margin=dict(l=0, r=0, t=30, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_side:
        st.subheader("📊 Market Drivers")
        st.caption("What's moving the Baht today?")
        
        drivers = {
            'Gold': latest['gold'],
            'Oil': latest['oil'],
            'DXY': latest['dxy'],
            'Bond Yield': latest['bond_yield']
        }
        driver_df = pd.DataFrame.from_dict(drivers, orient='index', columns=['Value'])
        st.dataframe(driver_df)
        
    # --- 3. Correlation ---
    st.markdown("---")
    st.subheader("🔗 Feature Analysis")
    c1, c2 = st.columns(2)
    
    with c1:
        # Correlation
        df_norm = df.copy()
        df_norm['thb_norm'] = (df['thb_usd'] - df['thb_usd'].mean()) / df['thb_usd'].std()
        df_norm['gold_norm'] = (df['gold'] - df['gold'].mean()) / df['gold'].std()
        
        fig_corr = go.Figure()
        fig_corr.add_trace(go.Scatter(x=df['record_date'], y=df_norm['thb_norm'], name='THB/USD'))
        fig_corr.add_trace(go.Scatter(x=df['record_date'], y=df_norm['gold_norm'], name='Gold Price', line=dict(dash='dot')))
        fig_corr.update_layout(template="plotly_dark", height=300, title="THB vs Gold Correlation")
        st.plotly_chart(fig_corr, use_container_width=True)
        
    with c2:
        # Volatility
        fig_vol = px.bar(df, x='record_date', y='volatility_5', title="Volatility Risk")
        fig_vol.update_layout(template="plotly_dark", height=300)
        fig_vol.update_traces(marker_color=['red' if x == df['volatility_5'].iloc[-1] else 'blue' for x in df['volatility_5']])
        st.plotly_chart(fig_vol, use_container_width=True)

else:
    st.warning("Data Pipeline is running... Please wait.")

if st.button('🔄 Refresh Data'):
    st.rerun()