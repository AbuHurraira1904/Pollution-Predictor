import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from features import (EPA_BINS, EPA_LABELS, FEATURES, MODEL_DIR, RESULTS_DIR,
                             build_features, epa_code, load_daily)
from models import forecast

COLORS = ["#00b050", "#d4b800", "#ff7e00", "#e02020", "#8f3f97", "#7e0023"]
ADVICE = [
    "Air quality is satisfactory. Enjoy outdoor activities.",
    "Acceptable for most people. Unusually sensitive people may want to cut back on long outdoor effort.",
    "Children, older adults and people with heart or lung conditions should limit prolonged outdoor activity.",
    "Everyone should reduce prolonged outdoor exertion. A mask (N95/KN95) helps outdoors.",
    "Avoid outdoor activity where possible and keep windows closed.",
    "Stay indoors, use an air purifier if you have one, and avoid any outdoor exertion.",
]

st.set_page_config(page_title="Pakistan PM2.5 forecast", layout="wide")


@st.cache_data
def load_features():
    return build_features(load_daily())


@st.cache_resource
def load_bundle():
    try:
        return joblib.load(MODEL_DIR / "final_model.joblib")
    except Exception:
        import train
        info = json.loads((RESULTS_DIR / "best_params.json").read_text())
        usable, cities = train.load_data()
        name = info["best_model"]
        return train.save_final(name, info["params"][name], usable, cities)


def predict_rows(model, cities, rows):
    X = rows[FEATURES].copy()
    X["city"] = pd.Categorical(X["city"].astype(str), categories=cities)
    return forecast(model, X)


def category_box(code):
    st.markdown(
        f"<div style='background:{COLORS[code]};color:white;padding:14px 18px;border-radius:8px;"
        f"font-size:1.1rem;font-weight:600'>{EPA_LABELS[code]}</div>",
        unsafe_allow_html=True,
    )


def history_chart(history, forecast_day, predicted, actual):
    fig, ax = plt.subplots(figsize=(10, 4))
    top = max(history["pm25_t0"].max(), predicted, actual if actual == actual else 0) * 1.15
    for i, color in enumerate(COLORS):
        low, high = EPA_BINS[i], min(EPA_BINS[i + 1], top)
        if low < top:
            ax.axhspan(low, high, color=color, alpha=0.12)
    ax.plot(history["date"], history["pm25_t0"], color="black", marker="o", ms=3, label="measured")
    ax.scatter([forecast_day], [predicted], color="tab:blue", s=70, zorder=3, label="forecast")
    if actual == actual:
        ax.scatter([forecast_day], [actual], color="black", marker="x", s=70, zorder=3, label="what happened")
    ax.set_ylim(0, top)
    ax.set_ylabel("daily mean PM2.5 (µg/m³)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    return fig


data = load_features()
bundle = load_bundle()
model = bundle["model"]
present = set(data["city"].astype(str))
cities = [c for c in bundle["cities"] if c in present]
valid = data[data["pm25_t0"].notna() & data["city"].astype(str).isin(cities)]

st.title("Pakistan PM2.5 forecast")
st.caption("Predicts the daily mean PM2.5 for the day after the date you pick, using OpenAQ monitoring data.")

st.sidebar.header("Choose a forecast")
city = st.sidebar.selectbox("City", cities, index=cities.index("Lahore") if "Lahore" in cities else 0)
city_rows = valid[valid["city"].astype(str) == city]
latest = city_rows["date"].max()
as_of = st.sidebar.date_input(
    "Last measured day",
    value=latest.date(),
    min_value=city_rows["date"].min().date(),
    max_value=latest.date(),
    help="The forecast is for the following day.",
)
as_of = pd.Timestamp(as_of)
st.sidebar.caption(f"Latest data in the dataset: {latest.date()}")

tab_forecast, tab_cities, tab_model = st.tabs(["Forecast", "All cities", "About the model"])

with tab_forecast:
    row = city_rows[city_rows["date"] == as_of]
    if row.empty:
        st.warning(f"No PM2.5 measurement for {city} on {as_of.date()}. Pick another day.")
    else:
        predicted = float(predict_rows(model, bundle["cities"], row)[0])
        today = float(row["pm25_t0"].iloc[0])
        actual = float(row["target"].iloc[0]) if pd.notna(row["target"].iloc[0]) else float("nan")
        forecast_day = as_of + pd.Timedelta(days=1)
        code = int(epa_code([predicted])[0])

        left, mid, right = st.columns(3)
        left.metric(f"Forecast for {forecast_day.date()}", f"{predicted:.0f} µg/m³", f"{predicted - today:+.0f} vs {as_of.date()}")
        mid.metric(f"Measured on {as_of.date()}", f"{today:.0f} µg/m³")
        with right:
            st.write("Expected category")
            category_box(code)
        st.info(ADVICE[code])

        if actual == actual:
            st.write(f"**What happened:** {actual:.0f} µg/m³ ({EPA_LABELS[int(epa_code([actual])[0])]}), "
                     f"an error of {predicted - actual:+.0f} µg/m³.")
            st.caption("This day was part of the data the deployed model was trained on, so the comparison is optimistic. "
                       "The honest accuracy figures are under About the model.")

        history = city_rows[(city_rows["date"] <= as_of) & (city_rows["date"] > as_of - pd.Timedelta(days=30))]
        st.pyplot(history_chart(history, forecast_day, predicted, actual))

with tab_cities:
    day_rows = valid[valid["date"] == as_of]
    if day_rows.empty:
        st.warning("No measurements for this day.")
    else:
        guesses = predict_rows(model, bundle["cities"], day_rows)
        table = pd.DataFrame({
            "City": day_rows["city"].astype(str).to_numpy(),
            f"Measured {as_of.date()}": day_rows["pm25_t0"].round(0).to_numpy(),
            f"Forecast {(as_of + pd.Timedelta(days=1)).date()}": np.round(guesses),
            "Category": [EPA_LABELS[int(c)] for c in epa_code(guesses)],
        }).sort_values(f"Forecast {(as_of + pd.Timedelta(days=1)).date()}", ascending=False)
        st.dataframe(table, hide_index=True, width="stretch")

with tab_model:
    st.write(f"**Model:** {bundle['name']}, trained on data through {bundle['trained_through'].date()}.")
    st.write(
        "It is one model shared by all cities. Inputs are today's and recent PM2.5, 7-day trends, PM10, temperature, "
        "humidity, PM2.5 in neighbouring cities, and whether the forecast day falls in the October to February smog season."
    )
    metrics_file = RESULTS_DIR / "holdout_metrics.csv"
    if metrics_file.exists():
        st.subheader("Accuracy on days the model had not seen")
        st.caption("Holdout from 1 September 2026. MAE and RMSE are in µg/m³. Lower is better.")
        st.dataframe(pd.read_csv(metrics_file).round(2), hide_index=True, width="stretch")
    for image, caption in [("model_comparison.png", "Holdout error by model"),
                           ("feature_importance.png", "Which inputs matter most")]:
        if (RESULTS_DIR / image).exists():
            st.image(str(RESULTS_DIR / image), caption=caption)
    st.subheader("Limits")
    st.write(
        "Only one year of data is available, so the model has seen a single smog season. "
        "It forecasts one day ahead and cannot anticipate rain, wind shifts or crop-burning events that are not yet visible in the measurements. "
        "Severe days tend to be under-predicted. Daily means are medians across monitors, and the monitor network is sparse in some cities."
    )
