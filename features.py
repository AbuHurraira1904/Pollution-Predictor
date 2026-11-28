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