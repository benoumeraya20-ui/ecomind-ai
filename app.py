import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="EcoMind AI | Smart Campus Energy",
    page_icon="🌱",
    layout="wide"
)

st.markdown("""
<style>
    .stApp {background: linear-gradient(180deg, #f6fbf7 0%, #ffffff 38%);}
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px;}
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e3eee6;
        padding: 18px 20px;
        border-radius: 14px;
        box-shadow: 0 3px 14px rgba(20, 70, 40, 0.04);
    }
    [data-testid="stMetricLabel"] p {color: #557362; font-weight: 600;}
    [data-testid="stMetricValue"] {color: #153d2a;}
    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #103d2a, #23734b);
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero p {color: #e0f2e7; margin-bottom: 0;}
    .section-note {color: #607568; font-size: 0.92rem;}
    div[data-testid="stTabs"] button {font-weight: 600;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
    <h1>🌱 EcoMind AI</h1>
    <h3>Smart Campus Energy Optimizer</h3>
    <p>Turn energy data into clearer insights and more informed sustainability decisions.</p>
</div>
""", unsafe_allow_html=True)

def sample_data():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-11-01", periods=60, freq="D")
    consumption = rng.normal(120, 18, 60)
    consumption[15] = 220
    consumption[38] = 205
    return pd.DataFrame({"date": dates, "consumption": np.round(consumption, 2)})

with st.sidebar:
    st.header("⚙️ Analysis settings")
    uploaded_file = st.file_uploader("Upload energy data (CSV)", type=["csv"])
    contamination = st.slider(
        "Expected anomaly proportion",
        min_value=0.01,
        max_value=0.15,
        value=0.05,
        step=0.01,
        help="This controls the expected proportion of unusual records flagged by Isolation Forest."
    )
    st.caption("Use a CSV containing at least one numeric consumption column.")
    st.divider()
    st.caption("EcoMind AI · Prototype")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(df):,} rows from {uploaded_file.name}.")
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        st.stop()
else:
    df = sample_data()
    st.info("Demo mode: synthetic sample data is displayed. Upload a CSV from the sidebar to analyze your own data.")

if df.empty:
    st.error("The dataset is empty. Upload a CSV containing data rows.")
    st.stop()

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
if not numeric_columns:
    st.error("No numeric columns were found. Your CSV needs a numeric energy-consumption column.")
    st.stop()

date_candidates = [
    col for col in df.columns
    if any(token in col.lower() for token in ("date", "time", "timestamp"))
]

with st.container():
    left, right = st.columns([2, 1])
    with left:
        selected_column = st.selectbox("Energy / consumption column", numeric_columns)
    with right:
        selected_date = st.selectbox("Date / time column (optional)", ["None"] + date_candidates)

values = pd.to_numeric(df[selected_column], errors="coerce")
valid_mask = values.notna() & np.isfinite(values)
analysis_df = df.loc[valid_mask].copy()
analysis_df["consumption"] = values.loc[valid_mask].astype(float).to_numpy()

if len(analysis_df) < 10:
    st.warning(f"Only {len(analysis_df)} valid numeric records were found. At least 10 are recommended for reliable anomaly detection.")
    st.dataframe(analysis_df.head(20), use_container_width=True)
    st.stop()

if selected_date != "None":
    analysis_df["analysis_date"] = pd.to_datetime(analysis_df[selected_date], errors="coerce")
    if analysis_df["analysis_date"].notna().any():
        analysis_df = analysis_df.sort_values("analysis_date")
        x_column = "analysis_date"
        x_label = selected_date
    else:
        analysis_df["record_number"] = np.arange(1, len(analysis_df) + 1)
        x_column = "record_number"
        x_label = "Record"
else:
    analysis_df["record_number"] = np.arange(1, len(analysis_df) + 1)
    x_column = "record_number"
    x_label = "Record"

model = IsolationForest(
    n_estimators=200,
    contamination=contamination,
    random_state=42
)
features = analysis_df[["consumption"]].to_numpy()
predictions = model.fit_predict(features)
analysis_df["anomaly_status"] = np.where(predictions == -1, "Anomaly", "Normal")
analysis_df["anomaly_score"] = -model.decision_function(features)

consumption = analysis_df["consumption"]
anomalies = analysis_df[analysis_df["anomaly_status"] == "Anomaly"].copy()
total = float(consumption.sum())
average = float(consumption.mean())
peak = float(consumption.max())
median = float(consumption.median())
minimum = float(consumption.min())
std_dev = float(consumption.std())
variation = (std_dev / average * 100) if average else 0
anomaly_rate = len(anomalies) / len(analysis_df) * 100

st.divider()
st.header("Energy overview")
st.markdown('<p class="section-note">Key indicators calculated from valid numeric records in the selected dataset.</p>', unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total consumption", f"{total:,.2f}")
m2.metric("Average consumption", f"{average:,.2f}")
m3.metric("Peak consumption", f"{peak:,.2f}")
m4.metric("Anomalies detected", f"{len(anomalies):,}", f"{anomaly_rate:.1f}% of valid records")

tab_overview, tab_anomalies, tab_recommendations, tab_data = st.tabs([
    "📈 Consumption analysis",
    "🧠 Anomaly insights",
    "🌿 Recommendations",
    "📄 Dataset"
])

with tab_overview:
    st.subheader("Consumption pattern")
    chart_df = analysis_df.copy()
    fig = px.scatter(
        chart_df,
        x=x_column,
        y="consumption",
        color="anomaly_status",
        color_discrete_map={"Normal": "#23966b", "Anomaly": "#e45b55"},
        hover_data={"anomaly_score": ":.4f", "consumption": ":.2f", x_column: True},
        labels={
            x_column: x_label,
            "consumption": "Consumption",
            "anomaly_status": "Model result",
            "anomaly_score": "Anomaly score"
        },
        title="Consumption records and detected anomalies"
    )
    fig.update_traces(marker={"size": 9, "opacity": 0.85})
    fig.update_layout(
        plot_bgcolor="white",
        paper_bgcolor="white",
        legend_title_text="Detection",
        margin=dict(l=10, r=10, t=55, b=10)
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Red points are records flagged by Isolation Forest. A flagged record is an investigation signal, not proof of energy waste.")

    h1, h2 = st.columns(2)
    with h1:
        distribution = px.histogram(
            analysis_df,
            x="consumption",
            nbins=20,
            title="Consumption distribution",
            labels={"consumption": "Consumption"},
            color_discrete_sequence=["#31966d"]
        )
        distribution.update_layout(plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(distribution, use_container_width=True)
    with h2:
        st.metric("Median consumption", f"{median:,.2f}")
        st.metric("Minimum consumption", f"{minimum:,.2f}")
        st.metric("Consumption variability (CV)", f"{variation:.1f}%")

with tab_anomalies:
    st.subheader("Machine learning detection")
    st.write("Isolation Forest evaluates how isolated each consumption record is relative to the selected numeric feature.")
    if anomalies.empty:
        st.success("No records were flagged with the current model setting.")
    else:
        st.warning(f"{len(anomalies)} records were flagged for review.")
        display_columns = []
        if selected_date != "None" and selected_date in anomalies.columns:
            display_columns.append(selected_date)
        display_columns += ["consumption", "anomaly_score", "anomaly_status"]
        st.dataframe(
            anomalies[display_columns].sort_values("anomaly_score", ascending=False),
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
            "⬇️ Download anomaly records",
            data=anomalies.to_csv(index=False).encode("utf-8"),
            file_name="ecomind_anomaly_records.csv",
            mime="text/csv"
        )
    st.caption("Anomaly score is derived from the model's decision function; larger values indicate records more strongly separated as unusual.")

with tab_recommendations:
    st.subheader("Evidence-based review suggestions")
    recommendations = []
    if peak > average * 1.5:
        recommendations.append(("Review peak periods", f"The maximum value ({peak:,.2f}) is more than 1.5 times the dataset average ({average:,.2f}). Check the corresponding time period and equipment activity."))
    if len(anomalies):
        recommendations.append(("Investigate flagged records", f"The model flagged {len(anomalies)} record(s). Compare their timestamps, occupancy, and equipment logs before deciding on corrective action."))
    if variation >= 30:
        recommendations.append(("Understand consumption variability", f"The coefficient of variation is {variation:.1f}%. Compare operating schedules and occupancy patterns to understand the fluctuations."))
    if not recommendations:
        recommendations.append(("Continue monitoring", "The current analysis did not identify a strong peak or high variability using these simple indicators. Continue collecting data and compare periods over time."))
    recommendations.append(("Validate before acting", "Review each finding with campus facility staff. Model flags are indicators for investigation, not confirmed causes or guaranteed savings."))
    for number, (title, detail) in enumerate(recommendations, 1):
        with st.container(border=True):
            st.markdown(f"**{number}. {title}**")
            st.write(detail)

    st.info("Recommendations are generated from the uploaded dataset's calculated indicators. They do not estimate financial savings.")

with tab_data:
    st.subheader("Validated dataset")
    st.write(f"{len(analysis_df):,} valid records · {len(df) - len(analysis_df):,} rows excluded due to missing or non-finite consumption values.")
    st.dataframe(analysis_df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download full analysis",
        data=analysis_df.to_csv(index=False).encode("utf-8"),
        file_name="ecomind_full_analysis.csv",
        mime="text/csv"
    )

st.divider()
st.caption("EcoMind AI prototype · Python · Streamlit · Pandas · Plotly · Scikit-learn · Isolation Forest")
st.caption("Detection results are statistical indicators for human review. They do not establish the cause of unusual consumption or prove energy waste.")
