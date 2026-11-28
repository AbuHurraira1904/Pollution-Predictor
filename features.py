from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "clean_daily.csv.gz"
RESULTS_DIR = ROOT / "results"
MODEL_DIR = ROOT / "saved_model"

HOLDOUT_START = pd.Timestamp("2026-09-01")

NEIGHBORS = {
    "Lahore": ["Gujranwala", "Faisalabad"],
    "Gujranwala": ["Lahore"],
    "Faisalabad": ["Lahore", "Multan"],
    "Multan": ["Faisalabad"],
    "Islamabad": ["Rawalpindi", "Peshawar"],
    "Rawalpindi": ["Islamabad", "Peshawar"],
    "Peshawar": ["Islamabad", "Rawalpindi"],
}

EPA_BINS = [0, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]
EPA_LABELS = ["Good", "Moderate", "Unhealthy for Sensitive Groups",
              "Unhealthy", "Very Unhealthy", "Hazardous"]

NUMERIC = [
    "pm25_t0", "pm25_t1", "pm25_t2", "pm25_t3", "pm25_t6",
    "pm25_roll3", "pm25_roll7", "pm25_max7", "pm25_change", "pm25_peak",
    "pm10_mean", "pm_ratio", "temp_mean", "temp_min", "temp_max", "rh_mean",
    "pm25_hours", "neighbor_pm25", "smog_season", "is_weekend",
]
FEATURES = NUMERIC + ["city"]


def load_daily(path=DATA_FILE):
    daily = pd.read_csv(path, parse_dates=["date"])
    return daily.sort_values(["city", "date"]).reset_index(drop=True)


def epa_code(values):
    return np.asarray(pd.cut(np.asarray(values, dtype=float), bins=EPA_BINS, labels=False, include_lowest=True))

def build_features(daily):
    df = daily.sort_values(["city", "date"]).reset_index(drop=True)
    gaps = df.groupby("city")["date"].diff().dropna()
    if (gaps != pd.Timedelta(days=1)).any():
        raise ValueError("daily table has missing calendar days, run clean.py again")

    by_city = df.groupby("city")
    df["pm25_t0"] = df["pm25_mean"]
    for lag in (1, 2, 3, 6):
        df[f"pm25_t{lag}"] = by_city["pm25_mean"].shift(lag)
    df["pm25_roll3"] = by_city["pm25_mean"].transform(lambda s: s.rolling(3, min_periods=2).mean())
    df["pm25_roll7"] = by_city["pm25_mean"].transform(lambda s: s.rolling(7, min_periods=4).mean())
    df["pm25_max7"] = by_city["pm25_max"].transform(lambda s: s.rolling(7, min_periods=4).max())
    df["pm25_change"] = df["pm25_t0"] - df["pm25_t1"]
    df["pm25_peak"] = df["pm25_max"]
    df["pm_ratio"] = df["pm25_mean"] / df["pm10_mean"].where(df["pm10_mean"] > 0)

    pivot = df.pivot(index="date", columns="city", values="pm25_mean")
    neighbor = pd.DataFrame({
        city: pivot[[n for n in NEIGHBORS.get(city, []) if n in pivot.columns]].mean(axis=1)
        for city in pivot.columns
    })
    neighbor = neighbor.reset_index().melt(id_vars="date", var_name="city", value_name="neighbor_pm25")
    df = df.merge(neighbor, on=["city", "date"], how="left")
    df["neighbor_pm25"] = df["neighbor_pm25"].fillna(df["pm25_mean"])

    df["target"] = df.groupby("city")["pm25_mean"].shift(-1)
    df["target_date"] = df["date"] + pd.Timedelta(days=1)
    df["smog_season"] = df["target_date"].dt.month.isin([10, 11, 12, 1, 2]).astype(int)
    df["is_weekend"] = (df["target_date"].dt.dayofweek >= 5).astype(int)

    df["city"] = pd.Categorical(df["city"], categories=sorted(df["city"].unique()))
    keep = ["city", "date", "target_date", "target"] + NUMERIC
    return df[keep].sort_values(["city", "date"]).reset_index(drop=True)
