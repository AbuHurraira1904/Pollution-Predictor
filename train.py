import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import (FEATURES, HOLDOUT_START, MODEL_DIR, RESULTS_DIR,
                             build_features, epa_code, load_daily)
from models import GRIDS, build, candidates, forecast

BASELINES = ["Persistence", "7-day mean"]
MODEL_NAMES = BASELINES + ["Ridge", "Random forest", "LightGBM", "LightGBM (residual)"]
CV_FOLDS = 4
CV_DAYS = 30


def load_data():
    data = build_features(load_daily())
    cities = list(data["city"].cat.categories)
    usable = data.dropna(subset=["target", "pm25_t0"]).reset_index(drop=True)
    return usable, cities


def split(usable):
    before = usable["target_date"] < HOLDOUT_START
    return usable[before].reset_index(drop=True), usable[~before].reset_index(drop=True)


def fold_ranges():
    first = HOLDOUT_START - pd.Timedelta(days=CV_DAYS * CV_FOLDS)
    return [(first + pd.Timedelta(days=CV_DAYS * i), first + pd.Timedelta(days=CV_DAYS * (i + 1)))
            for i in range(CV_FOLDS)]


def fit(name, params, rows, cities):
    return build(name, params, cities).fit(rows[FEATURES], rows["target"])


def predict(model, rows):
    return forecast(model, rows[FEATURES])


def tune(name, rows, cities, n_iter=12):
    tried = []
    for params in candidates(GRIDS.get(name, {}), n_iter):
        errors = []
        for start, end in fold_ranges():
            fit_rows = rows[rows["target_date"] < start]
            val_rows = rows[(rows["target_date"] >= start) & (rows["target_date"] < end)]
            model = fit(name, params, fit_rows, cities)
            errors.append(mean_absolute_error(val_rows["target"], predict(model, val_rows)))
        tried.append((params, errors))

    best = min(tried, key=lambda t: np.mean(t[1]))[0]
    table = pd.DataFrame([
        {"params": json.dumps(p), **{f"fold{i + 1}": e for i, e in enumerate(errs)}, "cv_mae": np.mean(errs)}
        for p, errs in tried
    ]).sort_values("cv_mae").reset_index(drop=True)
    return best, table


def metrics(y, pred, high_cut):
    high = y >= high_cut
    return {
        "MAE": mean_absolute_error(y, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": r2_score(y, pred),
        "MAE_high_days": mean_absolute_error(y[high], pred[high]),
        "bias": float(np.mean(pred - y)),
    }