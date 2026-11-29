# Pollution Predictor

Forecasts next-day PM2.5 for the main cities of Pakistan from OpenAQ monitoring data.

**Live app:** _add the Streamlit link here once deployed_

## Problem

Smog in Pakistan builds through the winter and is often severe in Punjab. People need to know the day before whether tomorrow's air will be unhealthy. This project collects a year of hourly OpenAQ readings, turns them into a clean city-day table, and trains models that predict tomorrow's daily mean PM2.5 for each city. A Streamlit app turns the forecast into a US EPA health category with simple advice.

## Dataset

- **Source:** OpenAQ v3 API, hourly values per sensor for Pakistan (pm25, pm10, temperature, relative humidity), roughly the last 365 days.
- **Cities:** Lahore, Karachi, Islamabad, Rawalpindi, Peshawar, Faisalabad, Multan, Quetta, Gujranwala. Each monitoring location is assigned to the nearest city centre if it is within 40 km. Everything else is dropped.
- **Raw size:** about 4.7 million hourly rows (21 MB gzipped) after removing mobile stations and empty readings.
- **Modelling table:** one row per city per day, about 371 days per city, saved as `data/clean_daily.csv.gz`.

| Column | Description |
|---|---|
| `city`, `date` | City and Pakistan-local day |
| `pm25_mean` / `pm25_max` / `pm25_hours` | Daily PM2.5 (µg/m³) and hours of coverage |
| `pm10_mean` | Daily PM10 |
| `temp_mean` / `temp_min` / `temp_max` | Temperature (°C) |
| `rh_mean` | Relative humidity (%) |

## Phase 1 summary

- Fetched a year of hourly data per sensor (`fetch_365.py`), trimmed the raw file (`debloat.py`, `compress.py`) and built a daily incremental update (`fetch_recent.py`, `run_daily.py`, optional GitHub Actions workflow `daily.yml`).
- Cleaning (`clean.py`): physical range checks, Fahrenheit conversion, hours under 50% complete dropped, median across stations per hour, then Pakistan-local daily statistics. A day needs at least 18 valid PM hours (12 for weather) or it becomes an explicit missing value.
- `coverage_report.py` checks per-city coverage and writes `cities.json`.
- `EDA/EDA.ipynb` explores the cleaned data: availability, distributions, health categories, seasonality, correlations, autocorrelation and the day-to-day change that sets the persistence baseline.

## Modelling

**Target:** the daily mean PM2.5 of the next day, per city. A row for day *t* uses only data up to day *t*.

**Features:** PM2.5 today and lags (1, 2, 3, 6 days), 3 and 7-day rolling means, 7-day maximum, day-to-day change, PM10 and PM2.5/PM10 ratio, temperature, humidity, hours of data, mean PM2.5 of neighbouring cities, a smog-season flag, a weekend flag and the city. Month and day of year are deliberately excluded because one year of data contains a single seasonal cycle a model could memorise.

**Models compared** (`models.py`):

| Model | Notes |
|---|---|
| Persistence | tomorrow = today, the baseline to beat |
| 7-day mean | tomorrow = last week's average |
| Ridge | standardised features, one-hot city |
| Random forest | tuned depth, leaf size, feature fraction |
| LightGBM | shallow and regularised, city as a categorical feature |
| LightGBM (residual) | predicts the change from today, which lets trees exceed the training range |

**Evaluation:** chronological only. Everything before 1 September 2026 is training data and September to November is the held-out test, the start of the second smog season. Hyperparameters are chosen by expanding-window cross-validation (four 30-day folds) inside the training period. Metrics are MAE, RMSE, R², MAE on the worst quarter of days, bias, and US EPA category accuracy with confusion matrices.

## Results

_Fill in after running `modeling.ipynb`. The numbers are in `results/holdout_metrics.csv`._

| Model | MAE | RMSE | R² | MAE on high days | Category accuracy |
|---|---|---|---|---|---|
| Persistence | | | | | |
| 7-day mean | | | | | |
| Ridge | | | | | |
| Random forest | | | | | |
| LightGBM | | | | | |
| LightGBM (residual) | | | | | |

Plots are saved in `results/`: model comparison, MAE by city, predicted vs actual, holdout time series, confusion matrices and feature importance.

**Limitations**
- One year of data means one smog season. The held-out autumn is compared against a model that has seen only one previous winter.
- The best model is picked on the holdout score, so its holdout numbers are slightly optimistic.
- Cross-validation folds fall in spring and summer when PM2.5 is low, so they rank settings but say little about winter performance.
- Wind, rain and crop-burning data are not used. Sudden clearing or spikes driven by them cannot be anticipated.

## Run it

```bash
pip install -r requirements.txt
```

**Data collection** (needs `.env` with `OPENAQ_API_KEY`, see `.env.example`):

```bash
python fetch_365.py
python coverage_report.py
python run_daily.py
```

**Modelling**, from the repo root:

```bash
python train.py
```

This tunes and compares all models, writes the tables to `results/` and saves the final model to `saved_model/final_model.joblib`. To see the plots and analysis, run `modeling.ipynb` top to bottom (`pip install notebook` first). The notebook writes the same files plus the figures.

**Web app:**

```bash
streamlit run app.py
```

**Deploy on Streamlit Community Cloud:** push the repo, create a new app, set the main file to `app.py`, and make sure `data/clean_daily.csv.gz`, `saved_model/final_model.joblib` and `results/` are committed. If the saved model fails to load on the server, the app rebuilds it from the data.

## Repository layout

```
config.py  fetch_365.py  fetch_recent.py  debloat.py  compress.py
clean.py  coverage_report.py  run_daily.py  cities.json  daily.yml
features.py            feature table and health categories
models.py              model definitions and tuning grids
train.py               tuning, evaluation and saving
modeling.ipynb         experiments, plots, analysis
app.py                 Streamlit web app
EDA/EDA.ipynb          exploratory analysis of the cleaned data
data/clean_daily.csv.gz
results/               metrics tables and figures
saved_model/           trained model
```

## Conclusion

_Fill in after the results are in._
