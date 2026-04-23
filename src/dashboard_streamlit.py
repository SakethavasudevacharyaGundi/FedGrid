from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
CSV_DIR = ROOT_DIR / "intermediate_csv"
OUTPUT_RUN_DIR = ROOT_DIR / "output" / "7day_run"


def pick_column(frame: pd.DataFrame, candidates: list[str]) -> str:
    for column in candidates:
        if column in frame.columns:
            return column
    raise KeyError(f"None of the expected columns found: {candidates}")

st.set_page_config(page_title="UK-DALE Energy Dashboard", layout="wide")
st.title("UK-DALE 7-Day Energy Dashboard")

house = st.selectbox("Select House", [1, 2, 5], index=0)

house_raw = pd.read_csv(CSV_DIR / f"house{house}.csv", parse_dates=["timestamp"])
house_cost = pd.read_csv(CSV_DIR / f"house{house}_cost.csv", parse_dates=["time"])
forecast = pd.read_csv(OUTPUT_RUN_DIR / "forecasts" / f"cost_forecast_house{house}.csv", parse_dates=["Hour"])
app_summary = pd.read_csv(OUTPUT_RUN_DIR / "metrics" / "appliance_extension" / "appliance_extension_summary.csv")

house_raw = house_raw.copy()
house_raw["fridge_on"] = (house_raw["fridge"] >= 50.0).astype(int)

# downsample to keep dashboard responsive
plot_raw = house_raw.iloc[::60, :]

col1, col2 = st.columns(2)

with col1:
    st.subheader("Live-style Load Curve (Mains) with Fridge ON/OFF")
    fig, ax1 = plt.subplots(figsize=(10, 4))
    ax1.plot(plot_raw["timestamp"], plot_raw["mains"], color="tab:blue", linewidth=1.0, label="Mains (W)")
    ax1.set_ylabel("Mains (W)", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.step(plot_raw["timestamp"], plot_raw["fridge_on"], where="post", color="tab:red", linewidth=1.0, label="Fridge ON/OFF")
    ax2.set_ylabel("Fridge ON(1)/OFF(0)", color="tab:red")
    ax1.set_xlabel("Time")
    fig.tight_layout()
    st.pyplot(fig)

with col2:
    st.subheader("Appliance Cost Breakdown")
    row = app_summary.loc[app_summary["House"] == house].iloc[0]
    fridge_col = pick_column(app_summary, ["Total Fridge Cost GBP", "Total Fridge Cost £"])
    kettle_col = pick_column(app_summary, ["Total Kettle Cost GBP", "Total Kettle Cost £"])
    microwave_col = pick_column(app_summary, ["Total Microwave Cost GBP", "Total Microwave Cost £"])
    dishwasher_col = pick_column(app_summary, ["Total Dishwasher Cost GBP", "Total Dishwasher Cost £"])
    labels = ["Fridge", "Kettle", "Microwave", "Dishwasher"]
    values = [
        float(row[fridge_col]),
        float(row[kettle_col]),
        float(row[microwave_col]),
        float(row[dishwasher_col]),
    ]
    fig2, ax = plt.subplots(figsize=(6, 4))
    ax.pie(values, labels=labels, autopct="%1.1f%%")
    ax.set_title(f"House {house} Appliance Cost Split")
    st.pyplot(fig2)

st.subheader("Hourly Mains Cost (7-Day Window)")
st.line_chart(house_cost.set_index("time")["mains_cost"])

st.subheader("Next 6 Hours Predicted Cost")
bar_df = forecast.copy()
bar_df = bar_df.set_index("Hour")
predicted_cost_col = pick_column(bar_df, ["Predicted Cost GBP", "Predicted Cost £"])
st.bar_chart(bar_df[predicted_cost_col])

st.caption("Data source: intermediate_csv and output/7day_run artifacts")
