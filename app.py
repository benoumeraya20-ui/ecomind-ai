
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="EcoMind AI",
    page_icon="🌱",
    layout="wide"
)

st.title("🌱 EcoMind AI")
st.subheader("Smart Campus Energy Optimizer")
st.write(
    "Analyze energy consumption, detect unusual patterns, "
    "and discover opportunities to reduce energy waste."
)

def sample_data():
    np.random.seed(42)
    dates = pd.date_range("2026-11-01", periods=60, freq="D")
    consumption = np.random.normal(120, 18, 60)
    consumption[15] = 220
    consumption[38] = 205

    return pd.DataFrame({
        "date": dates,
        "consumption": np.round(consumption, 2)
    })

uploaded_file = st.file_uploader(
    "Upload your energy dataset (CSV)",
    type=["csv"]
)

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        st.success("Dataset uploaded successfully.")
    except Exception as e:
        st.error(f"Could not read the file: {e}")
        st.stop()
else:
    st.info("Showing synthetic demonstration data. Upload your own CSV to analyze it.")
    df = sample_data()

if df.empty:
    st.error("The dataset is empty.")
    st.stop()

st.write("### Dataset preview")
st.dataframe(df.head(10), use_container_width=True)

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

if not numeric_columns:
    st.error("Your CSV must contain at least one numeric consumption column.")
    st.stop()

date_columns = [
    col for col in df.columns
    if "date" in col.lower() or "time" in col.lower()
]

selected_column = st.selectbox(
    "Select energy consumption column",
    numeric_columns
)

selected_date = None

if date_columns:
    selected_date = st.selectbox(
        "Select date column",
        date_columns
    )

values = pd.to_numeric(
    df[selected_column], errors="coerce"
)

valid = values.notna() & np.isfinite(values)

analysis_df = df.loc[valid].copy()
analysis_df["consumption"] = values[valid].astype(float)

if len(analysis_df) < 10:
    st.warning("At least 10 valid rows are recommended for anomaly detection.")
    st.stop()

consumption = analysis_df["consumption"]

total = consumption.sum()
average = consumption.mean()
peak = consumption.max()

model = IsolationForest(
    contamination=0.05,
    random_state=42
)

analysis_df["anomaly"] = model.fit_predict(
    consumption.to_numpy().reshape(-1, 1)
)

analysis_df["anomaly_label"] = analysis_df["anomaly"].map({
    1: "Normal",
    -1: "Anomaly"
})

anomalies = analysis_df[
    analysis_df["anomaly"] == -1
]

st.divider()
st.header("Energy Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Consumption", f"{total:,.2f}")
c2.metric("Average Consumption", f"{average:,.2f}")
c3.metric("Peak Consumption", f"{peak:,.2f}")
c4.metric("Detected Anomalies", len(anomalies))

st.divider()
st.header("Consumption Analysis")

if selected_date:
    analysis_df[selected_date] = pd.to_datetime(
        analysis_df[selected_date], errors="coerce"
    )
    analysis_df = analysis_df.sort_values(selected_date)

    fig = px.line(
        analysis_df,
        x=selected_date,
        y="consumption",
        title="Energy Consumption Over Time",
        markers=True
    )
else:
    analysis_df["record"] = range(1, len(analysis_df) + 1)
    fig = px.line(
        analysis_df,
        x="record",
        y="consumption",
        title="Energy Consumption by Record",
        markers=True
    )

st.plotly_chart(fig, use_container_width=True)

st.header("AI Anomaly Detection")

if anomalies.empty:
    st.success("No unusual consumption patterns were detected.")
else:
    st.warning(f"{len(anomalies)} unusual records were detected.")
    st.dataframe(
        anomalies,
        use_container_width=True
    )

st.divider()
st.header("Smart Energy Recommendations")

recommendations = []

if peak > average * 1.5:
    recommendations.append(
        "Investigate peak consumption periods to identify possible energy waste."
    )

if len(anomalies) > 0:
    recommendations.append(
        "Review unusual consumption records and check equipment operating conditions."
    )

if peak > 0:
    recommendations.append(
        "Consider scheduling high-energy activities during more efficient operating periods."
    )

recommendations.append(
    "Continue monitoring consumption regularly to evaluate energy-saving actions."
)

for i, recommendation in enumerate(recommendations, 1):
    st.write(f"**{i}.** {recommendation}")

st.caption(
    "EcoMind AI prototype. Anomaly detection uses Isolation Forest. "
    "Results are indicators for investigation, not proof of energy waste."
)
