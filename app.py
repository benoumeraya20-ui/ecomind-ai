import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="EcoMind AI | Smart Campus Energy", page_icon="🌿", layout="wide")

st.markdown("""
<style>
.stApp{background:linear-gradient(180deg,#f4faf6 0%,#fff 42%)}
.block-container{padding-top:1.8rem;padding-bottom:3rem;max-width:1450px}
[data-testid="stMetric"]{background:#fff;border:1px solid #e0ece4;padding:17px 19px;border-radius:15px;box-shadow:0 3px 14px rgba(20,70,40,.045)}
[data-testid="stMetricLabel"] p{color:#557362;font-weight:600}
[data-testid="stMetricValue"]{color:#153d2a}
.hero{padding:1.7rem 1.9rem;border-radius:20px;background:linear-gradient(120deg,#103d2a,#23734b 72%,#31966d);color:white;margin-bottom:1.1rem}
.hero p{color:#e0f2e7;margin-bottom:0}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🌿 EcoMind AI</h1>
<h3>Smart Campus Energy Optimizer</h3>
<p>Understand campus energy patterns, investigate unusual activity, and make evidence-based sustainability decisions.</p>
</div>
""", unsafe_allow_html=True)

def sample_data():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-11-01", periods=90, freq="D")
    occupancy = rng.integers(280, 900, size=90)
    temperature = rng.normal(22, 4, size=90).clip(10, 34)
    consumption = 70 + occupancy * 0.055 + temperature * 1.15 + rng.normal(0, 8, 90)
    consumption[18] += 75
    consumption[57] += 95
    consumption[76] += 65
    return pd.DataFrame({"date": dates, "consumption_kwh": np.round(consumption, 2), "occupancy": occupancy, "temperature_c": np.round(temperature, 1)})

with st.sidebar:
    st.header(":material/tune: Workspace")
    uploaded_file = st.file_uploader("Upload campus energy data", type=["csv"])
    st.divider()
    st.subheader(":material/model_training: Machine learning")
    contamination = st.slider("Expected anomaly proportion", 0.01, 0.20, 0.05, 0.01, help="Model setting: expected share of records flagged, not a measured error rate.")
    estimators = st.select_slider("Model size", options=[100, 200, 300, 500], value=200)
    st.divider()
    st.subheader(":material/eco: Optional impact estimates")
    energy_unit = st.text_input("Energy unit", "kWh")
    tariff = st.number_input("Cost per energy unit", min_value=0.0, value=0.0, step=0.01)
    currency = st.text_input("Currency label", "USD", max_chars=8)
    emission_factor = st.number_input("Emission factor (kg CO₂e per unit)", min_value=0.0, value=0.0, step=0.01, help="Use a verified factor from your utility or local authority. Leave 0 if unknown.")

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success(f"Loaded {len(df):,} rows from {uploaded_file.name}.")
    except Exception as exc:
        st.error(f"Could not read this CSV: {exc}")
        st.stop()
else:
    df = sample_data()
    st.info("Demo mode: synthetic sample data. Upload your own CSV from the sidebar to analyze it.")

if df.empty:
    st.error("The dataset is empty.")
    st.stop()

numeric_columns = df.select_dtypes(include=np.number).columns.tolist()
if not numeric_columns:
    st.error("No numeric columns found. Your CSV needs a numeric consumption column.")
    st.stop()

date_candidates = [c for c in df.columns if any(k in c.lower() for k in ("date", "time", "timestamp"))]
st.subheader(":material/settings: 1 · Configure analysis")
c1, c2 = st.columns([2, 1])
with c1:
    selected_column = st.selectbox("Primary energy-consumption column", numeric_columns)
with c2:
    selected_date = st.selectbox("Date / time column", ["None"] + date_candidates)

extra_candidates = [c for c in numeric_columns if c != selected_column]
extra_features = st.multiselect("Additional AI context features (optional)", extra_candidates, default=[], help="Examples: occupancy, temperature, building load. Avoid IDs and unrelated numeric columns.")
feature_columns = [selected_column] + extra_features

values = pd.to_numeric(df[selected_column], errors="coerce")
valid = values.notna() & np.isfinite(values)
analysis = df.loc[valid].copy()
analysis["consumption"] = values.loc[valid].astype(float).to_numpy()
if len(analysis) < 10:
    st.warning("At least 10 valid consumption records are recommended.")
    st.dataframe(analysis.head(20), use_container_width=True)
    st.stop()

if selected_date != "None":
    analysis["analysis_date"] = pd.to_datetime(analysis[selected_date], errors="coerce")
    if analysis["analysis_date"].notna().any():
        analysis = analysis.sort_values("analysis_date").reset_index(drop=True)
        x_col, x_label = "analysis_date", selected_date
    else:
        analysis["record_number"] = np.arange(1, len(analysis) + 1)
        x_col, x_label = "record_number", "Record"
else:
    analysis["record_number"] = np.arange(1, len(analysis) + 1)
    x_col, x_label = "record_number", "Record"

matrix = pd.DataFrame(index=analysis.index)
used_features = []
for col in feature_columns:
    series = pd.to_numeric(analysis[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    if series.notna().sum() == 0:
        continue
    matrix[col] = series.fillna(series.median())
    used_features.append(col)

if not used_features:
    st.error("No usable numeric features were found.")
    st.stop()

model = IsolationForest(n_estimators=estimators, contamination=contamination, random_state=42)
x = matrix[used_features].to_numpy()
analysis["anomaly_status"] = np.where(model.fit_predict(x) == -1, "Anomaly", "Normal")
analysis["anomaly_score"] = -model.decision_function(x)

cons = analysis["consumption"]
anomalies = analysis[analysis["anomaly_status"] == "Anomaly"].copy()
total, average, peak = float(cons.sum()), float(cons.mean()), float(cons.max())
median, minimum = float(cons.median()), float(cons.min())
cv = float(cons.std() / average * 100) if average else 0.0
anomaly_rate = len(anomalies) / len(analysis) * 100
mid = len(analysis) // 2
period_change = ((cons.iloc[mid:].mean() - cons.iloc[:mid].mean()) / abs(cons.iloc[:mid].mean()) * 100) if mid and cons.iloc[:mid].mean() != 0 else None

st.divider()
st.subheader(":material/monitoring: 2 · Campus energy overview")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total consumption", f"{total:,.2f} {energy_unit}")
m2.metric("Average per record", f"{average:,.2f} {energy_unit}")
m3.metric("Peak record", f"{peak:,.2f} {energy_unit}")
m4.metric("AI-flagged records", f"{len(anomalies):,}", f"{anomaly_rate:.1f}% of records")

if tariff > 0 or emission_factor > 0:
    cols = st.columns(2)
    if tariff > 0:
        cols[0].metric("Estimated energy cost", f"{total * tariff:,.2f} {currency}")
    if emission_factor > 0:
        cols[1].metric("Estimated emissions", f"{total * emission_factor:,.2f} kg CO₂e")
    st.caption("These estimates use only the tariff and emissions factor you entered; they are not independently verified.")

if period_change is not None:
    st.caption(f"Second-half average is {abs(period_change):.1f}% {'higher' if period_change > 0 else 'lower'} than the first half. This comparison does not explain the cause.")

overview, ai_tab, actions, data_tab = st.tabs([":material/monitoring: Trends & patterns", ":material/psychology: AI anomaly insights", ":material/lightbulb: Action plan", ":material/dataset: Data & export"])

with overview:
    st.subheader(":material/show_chart: Consumption trend")
    chart = analysis.copy()
    chart["rolling_average"] = chart["consumption"].rolling(window=max(3, min(7, len(chart)//3)), min_periods=1).mean()
    fig = px.line(chart, x=x_col, y="consumption", markers=True, labels={x_col: x_label, "consumption": f"Consumption ({energy_unit})"}, title="Energy consumption over time")
    fig.add_scatter(x=chart[x_col], y=chart["rolling_average"], mode="lines", name="Rolling average", line={"dash": "dash", "width": 3, "color": "#e0a33a"})
    flagged = chart[chart["anomaly_status"] == "Anomaly"]
    if not flagged.empty:
        fig.add_scatter(x=flagged[x_col], y=flagged["consumption"], mode="markers", name="Flagged records", marker={"color": "#df554d", "size": 12, "symbol": "x"})
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=55, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Dashed line: rolling average. Flagged points are signals for human investigation.")
    left, right = st.columns(2)
    with left:
        hist = px.histogram(analysis, x="consumption", nbins=24, title="Consumption distribution", color_discrete_sequence=["#31966d"])
        hist.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(hist, use_container_width=True)
    with right:
        st.metric("Median consumption", f"{median:,.2f} {energy_unit}")
        st.metric("Minimum consumption", f"{minimum:,.2f} {energy_unit}")
        st.metric("Variability (CV)", f"{cv:.1f}%")
        st.metric("Features used by AI", len(used_features))

with ai_tab:
    st.subheader(":material/psychology: Isolation Forest results")
    st.write(f"Analyzed {len(analysis):,} records using {len(used_features)} feature(s): {', '.join(used_features)}.")
    st.caption("Isolation Forest detects records that differ from the selected feature patterns. It does not identify the cause.")
    if anomalies.empty:
        st.success("No records were flagged with the current model settings.")
    else:
        st.warning(f"{len(anomalies)} records were flagged for review.")
        display = ([selected_date] if selected_date != "None" else []) + used_features + ["anomaly_score", "anomaly_status"]
        display = list(dict.fromkeys(c for c in display if c in anomalies.columns))
        st.dataframe(anomalies[display].sort_values("anomaly_score", ascending=False), use_container_width=True, hide_index=True)
        st.download_button(":material/download: Download flagged records", anomalies.to_csv(index=False).encode("utf-8"), "ecomind_anomaly_records.csv", "text/csv")

with actions:
    st.subheader(":material/task_alt: Data-driven review plan")
    recommendations = []
    if peak > average * 1.5:
        recommendations.append(("Investigate peak consumption", f"The maximum ({peak:,.2f} {energy_unit}) is over 1.5× the average. Check its timestamp, occupancy, and equipment logs."))
    if len(anomalies):
        recommendations.append(("Review AI-flagged records", f"{len(anomalies)} record(s) were flagged. Compare them with schedules, occupancy, and maintenance logs."))
    if cv >= 30:
        recommendations.append(("Understand consumption variability", f"The coefficient of variation is {cv:.1f}%. Compare operating hours, occupancy, and weather patterns."))
    if period_change is not None and abs(period_change) >= 10:
        recommendations.append(("Compare time periods", f"The second-half average is {abs(period_change):.1f}% {'higher' if period_change > 0 else 'lower'}. Check whether campus activity or conditions changed."))
    if not recommendations:
        recommendations.append(("Maintain a monitoring baseline", "No strong peak or high-variability trigger was found in these simple checks. Continue collecting consistent data."))
    recommendations.append(("Validate before implementing", "Discuss findings with facility staff. Model flags are investigation signals, not confirmed causes or guaranteed savings."))
    for i, (title, detail) in enumerate(recommendations, 1):
        with st.container(border=True):
            st.markdown(f"**{i}. {title}**")
            st.write(detail)
    st.info("EcoMind AI is a decision-support prototype. It does not automatically control campus equipment.")

with data_tab:
    st.subheader(":material/database: Dataset quality & export")
    a, b, c = st.columns(3)
    a.metric("Uploaded rows", f"{len(df):,}")
    b.metric("Valid consumption rows", f"{len(analysis):,}")
    c.metric("Excluded rows", f"{len(df) - len(analysis):,}")
    st.dataframe(analysis, use_container_width=True, hide_index=True)
    st.download_button(":material/download: Download full analysis", analysis.to_csv(index=False).encode("utf-8"), "ecomind_full_analysis.csv", "text/csv")

st.divider()
st.caption("EcoMind AI prototype · Python · Streamlit · Pandas · Plotly · Scikit-learn · Isolation Forest")
st.caption("Demo data is synthetic. Anomaly results are statistical indicators for human review and do not prove energy waste.")
