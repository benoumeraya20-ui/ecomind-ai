# EcoMind AI 🌿

**Smart Campus Energy Optimizer** — an AI-assisted decision-support prototype for understanding energy consumption, investigating unusual readings, and exploring sustainability scenarios.

## Live demo

[Open the EcoMind AI Streamlit app](https://ecomind-ai-dwuvuedhhrhfwmacib8xvp.streamlit.app/)

The app starts with a synthetic demonstration dataset. Upload a campus energy CSV to analyze your own records.

## The problem

Universities and institutions collect energy readings, but raw measurements can be difficult to interpret. Unusual peaks, inconsistent records, and limited visibility into usage patterns make it harder for facility teams to prioritize investigations and evaluate potential improvements.

## Our solution

EcoMind AI combines interactive data analysis with an unsupervised machine-learning model to help users:

- Explore total, average, peak, and variable energy consumption.
- Visualize consumption trends and weekday/weekend patterns when timestamps are available.
- Detect unusual records using **Isolation Forest**.
- Review evidence for flagged records against dataset baselines.
- Generate a practical, human-reviewed investigation plan.
- Simulate possible energy-reduction scenarios and estimate cost or emissions impacts when verified factors are provided.
- Inspect data quality, including missing values, negative or zero readings, duplicate rows, and invalid timestamps.
- Export flagged records, full analysis, and data-quality reports as CSV files.

## How it works

1. **Upload data:** provide a CSV containing a numeric energy-consumption column. Date/time and contextual numeric columns (such as occupancy or temperature) are optional.
2. **Configure analysis:** choose the consumption column, date/time field, and relevant context features.
3. **Detect anomalies:** Isolation Forest identifies records that differ from the selected feature patterns.
4. **Investigate:** inspect flagged measurements, compare them with dataset baselines, and validate them against operational records.
5. **Explore scenarios:** use the savings simulator to estimate the effect of a hypothetical reduction target.

## Technology stack

- Python
- Streamlit
- Pandas and NumPy
- Plotly
- Scikit-learn
- Isolation Forest

## Run locally

```bash
git clone https://github.com/benoumeraya20-ui/ecomind-ai.git
cd ecomind-ai
python -m venv .venv
```

Activate the virtual environment:

**Windows**
```bash
.venv\\Scripts\\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install dependencies and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Input data format

A minimal CSV can contain:

| date | consumption_kwh |
|---|---:|
| 2026-11-01 | 128.4 |
| 2026-11-02 | 119.7 |

Optional numeric context columns may include occupancy, temperature, or other operational measurements. Select only features that are meaningful for the facility being analyzed.

## Responsible-use notes

- The built-in demo dataset is synthetic.
- Anomaly flags are statistical signals for human review; they do **not** prove energy waste or identify its cause.
- Savings, cost, and emissions outputs are scenario estimates, not guaranteed results or engineering forecasts.
- Cost and emissions estimates depend on user-provided tariff and emission-factor values.
- EcoMind AI is a decision-support prototype and does not automatically control campus equipment.
- Validate data quality and consult facility staff before implementing operational changes.

## Project status

Prototype in active development. Planned improvements include richer building-level comparisons, explainable forecasting, and integration with verified campus meter data.
