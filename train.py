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

    


def category_scores(y, pred):
    actual, guess = epa_code(y).astype(int), epa_code(pred).astype(int)
    return {
        "category_accuracy": float(np.mean(actual == guess)),
        "within_one_category": float(np.mean(np.abs(actual - guess) <= 1)),
    }


def score_all(test, preds):
    y = test["target"].to_numpy()
    cut = np.quantile(y, 0.75)
    results = pd.DataFrame({name: {**metrics(y, p, cut), **category_scores(y, p)}
                            for name, p in preds.items()}).T
    results.index.name = "model"
    by_city = pd.DataFrame({
        name: (test["target"] - p).abs().groupby(test["city"], observed=True).mean()
        for name, p in preds.items()
    })
    return results, by_city


def pick_best(results):
    return results.drop(index=BASELINES)["MAE"].idxmin()


def save_final(name, params, usable, cities):
    model = fit(name, params, usable, cities)
    MODEL_DIR.mkdir(exist_ok=True)
    bundle = {
        "name": name,
        "model": model,
        "cities": cities,
        "trained_through": usable["target_date"].max(),
    }
    joblib.dump(bundle, MODEL_DIR / "final_model.joblib", compress=3)
    return bundle


def save_outputs(results, by_city, predictions, cv_summary, best_name, best_params):
    RESULTS_DIR.mkdir(exist_ok=True)
    results.round(4).to_csv(RESULTS_DIR / "holdout_metrics.csv")
    by_city.round(3).to_csv(RESULTS_DIR / "holdout_mae_by_city.csv")
    predictions.to_csv(RESULTS_DIR / "holdout_predictions.csv", index=False, float_format="%.3f")
    cv_summary.round(4).to_csv(RESULTS_DIR / "cv_summary.csv")
    info = {"best_model": best_name, "params": best_params}
    (RESULTS_DIR / "best_params.json").write_text(json.dumps(info, indent=2))


def main():
    usable, cities = load_data()
    train, test = split(usable)
    print(f"{len(train):,} training rows, {len(test):,} holdout rows from {HOLDOUT_START.date()}")

    best_params, cv_scores, preds = {}, {}, {}
    for name in MODEL_NAMES:
        best_params[name], table = tune(name, train, cities)
        cv_scores[name] = table["cv_mae"].iloc[0]
        preds[name] = predict(fit(name, best_params[name], train, cities), test)
        print(f"{name}: cv MAE {cv_scores[name]:.2f}")

    results, by_city = score_all(test, preds)
    print(results.round(2).to_string())

    best = pick_best(results)
    predictions = test[["city", "date", "target_date", "target"]].assign(**preds)
    cv_summary = pd.Series(cv_scores, name="cv_mae").rename_axis("model")
    save_outputs(results, by_city, predictions, cv_summary, best, best_params)
    save_final(best, best_params[best], usable, cities)
    print(f"best model: {best}, final model saved")


if __name__ == "__main__":
    main()
