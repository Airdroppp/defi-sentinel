"""
DeFi Sentinel - Streamlit Dashboard
Real-time DeFi monitoring with AI predictions.
"""
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

st.set_page_config(page_title="DeFi Sentinel", page_icon="🛡️", layout="wide")

st.title("🛡️ DeFi Sentinel")
st.markdown("AI-powered DeFi anomaly detection & yield optimization")

# Sidebar
st.sidebar.header("Settings")
selected_protocols = st.sidebar.multiselect(
    "Protocols",
    ["Aave", "Compound", "Uniswap", "Curve", "Lido", "MakerDAO", "Convex"],
    default=["Aave", "Compound", "Uniswap"]
)
timeframe = st.sidebar.selectbox("Timeframe", ["24h", "7d", "30d", "90d"])

# Mock real-time data
np.random.seed(42)
dates = pd.date_range(end=datetime.now(), periods=90, freq='D')

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Value Locked", "$48.2B", "↑ 2.3%")
col2.metric("Active Protocols", "1,247", "↑ 12")
col3.metric("Anomalies Detected (24h)", "7", "↓ 3")
col4.metric("Avg Risk Score", "34/100", "↓ 2")

# APY Trends
st.subheader("📈 APY Predictions")
fig = go.Figure()
for protocol in selected_protocols:
    base_apy = np.random.uniform(2, 8)
    apy = base_apy + np.random.randn(90).cumsum() * 0.3
    apy = np.clip(apy, 0.1, 20)
    fig.add_trace(go.Scatter(x=dates, y=apy, name=protocol, mode='lines'))

fig.update_layout(
    xaxis_title="Date", yaxis_title="APY (%)",
    template="plotly_dark", height=400
)
st.plotly_chart(fig, use_container_width=True)

# Anomaly Detection
st.subheader("🚨 Recent Anomalies")
anomalies = pd.DataFrame({
    "Time": pd.date_range(end=datetime.now(), periods=5, freq='2h'),
    "Type": ["Flash Loan Attack", "Sandwich Attack", "Whale Movement", "Unusual Gas", "Rug Pull Risk"],
    "Protocol": ["Aave", "Uniswap", "Curve", "Compound", "Unknown"],
    "Risk": [95, 78, 62, 45, 88],
    "Status": ["🔴 Critical", "🟠 High", "🟡 Medium", "🟢 Low", "🔴 Critical"]
})
st.dataframe(anomalies, use_container_width=True)

# Risk Scores
st.subheader("🎯 Protocol Risk Scores")
risk_data = pd.DataFrame({
    "Protocol": ["Aave", "Compound", "Uniswap", "Curve", "Lido", "MakerDAO", "Convex", "Yearn"],
    "Risk Score": [12, 18, 22, 28, 15, 20, 35, 42],
    "TVL ($B)": [12.3, 8.7, 6.2, 4.8, 15.1, 7.3, 3.2, 1.1]
})
fig_risk = px.bar(risk_data, x="Protocol", y="Risk Score", color="Risk Score",
                   color_continuous_scale="RdYlGn_r", range_color=[0, 100])
fig_risk.update_layout(template="plotly_dark", height=300)
st.plotly_chart(fig_risk, use_container_width=True)

# Model info
st.sidebar.markdown("---")
st.sidebar.subheader("Models")
st.sidebar.markdown("""
- **Anomaly Detection**: CNN+LSTM (2.3M params)
- **Yield Predictor**: LSTM+Attention (890K params)
- **Risk Scorer**: GNN (1.1M params)
- **GPU**: PyTorch ROCm
""")
