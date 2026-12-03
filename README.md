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

**Target:** the daily mean PM2.5 of the next day, per city. A row for day *t* uses only data up to day *t* (plus calendar facts about day *t+1* that are known in advance, such as the weekday and the season).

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

**Evaluation:** chronological only. Everything before 1 September 2026 is training data and September to November is the held-out test, the start of the second smog season (about 750 city-days). Hyperparameters are chosen by expanding-window cross-validation (four 30-day folds) inside the training period. Metrics are MAE, RMSE, R², MAE on the worst quarter of days, bias, and US EPA category accuracy with confusion matrices.

## Results

Held-out test, 1 September to 27 November 2026. MAE and RMSE are in µg/m³. "High days" are the worst quarter of test days. Bias is mean prediction minus actual, so a negative value means under-prediction. The numbers are in `results/holdout_metrics.csv`.

| Model | MAE | RMSE | R² | MAE on high days | Bias | Category accuracy | Within one category |
|---|---|---|---|---|---|---|---|
| Persistence | **14.55** | 22.92 | 0.851 | **27.84** | -2.57 | 72.2% | 99.5% |
| 7-day mean | 18.31 | 28.41 | 0.771 | 39.56 | -7.13 | 68.1% | 99.5% |
| Ridge | 14.65 | 23.48 | 0.844 | 29.86 | -3.47 | 72.5% | 99.7% |
| Random forest | 14.59 | **22.81** | **0.852** | 30.41 | -5.16 | **73.3%** | **99.9%** |
| LightGBM | 14.78 | 23.29 | 0.846 | 31.15 | -5.42 | 72.5% | 99.7% |
| LightGBM (residual) | 14.75 | 23.30 | 0.846 | 30.70 | -5.00 | 72.1% | 99.9% |

Random forest is the saved model because it has the lowest MAE among the trained models (`results/best_params.json`: 300 trees, depth 6, minimum leaf 20, all features per split).

**Cross-validation (training period, spring and summer folds):** mean MAE of 8.03 for persistence, 8.98 for the 7-day mean, 7.75 for Ridge, 7.54 for random forest, 7.46 for LightGBM and 7.51 for LightGBM (residual).

**MAE by city on the holdout** (`results/holdout_mae_by_city.csv`):

| City | Persistence | 7-day mean | Ridge | Random forest | LightGBM | LightGBM (residual) |
|---|---|---|---|---|---|---|
| Faisalabad | 20.4 | 22.8 | 18.3 | 21.3 | 19.7 | 19.7 |
| Gujranwala | 24.4 | 30.6 | 23.8 | 24.5 | 24.2 | 25.8 |
| Lahore | 21.5 | 30.5 | 21.9 | 21.7 | 21.4 | 20.9 |
| Multan | 19.7 | 22.5 | 23.0 | 19.5 | 21.2 | 21.4 |
| Peshawar | 16.4 | 20.5 | 15.7 | 17.5 | 18.7 | 17.3 |
| Islamabad | 7.9 | 10.7 | 7.6 | 6.9 | 7.6 | 7.7 |
| Rawalpindi | 7.6 | 10.2 | 7.4 | 6.8 | 7.0 | 7.3 |
| Karachi | 6.4 | 9.4 | 6.5 | 6.4 | 6.6 | 6.4 |
| Quetta | 6.6 | 7.4 | 7.7 | 6.8 | 6.7 | 6.3 |

Plots are saved in `results/`: model comparison, MAE by city, predicted vs actual, holdout time series, confusion matrices and feature importance.

### What the results show

- **Persistence is a very strong baseline.** Yesterday's PM2.5 explains 85% of the variance of today's (R² 0.851). No trained model beats it on MAE: the best, random forest, differs by 0.04 µg/m³, which is a tie. The models are slightly better on RMSE, R² and category accuracy, but by margins of about 0.5%, 0.001 and one percentage point, which are too small to call a real improvement without a significance test.
- **The models help in calmer conditions.** In cross-validation, on spring and summer days when PM2.5 is low, the tuned models beat persistence by about 6 to 7% MAE. On the autumn holdout that advantage disappears.
- **The holdout is much harder than the validation folds.** MAE roughly doubles, from about 7.5 in cross-validation to about 14.6 on the holdout, because the holdout covers the build-up to the smog peak, when levels are high and swing sharply from day to day.
- **Severe days are under-predicted.** Every model has negative bias and persistence is best on the worst quarter of days (27.8 versus 30.4 to 31.1). Regularised models pull predictions towards the typical level, so they miss spikes. They also cannot predict sudden clean-outs, which follow rain or wind that the data does not contain. The residual LightGBM, designed to extrapolate beyond the training range, reduced the bias slightly relative to LightGBM (-5.00 versus -5.42) but did not improve MAE.
- **Error scales with pollution level.** The Punjab cities and Peshawar have MAE of 16 to 24 µg/m³ while Karachi, Quetta, Islamabad and Rawalpindi are between 6 and 8. No single model wins everywhere: random forest is best in Islamabad, Rawalpindi, Karachi and Multan, Ridge in Faisalabad, Gujranwala and Peshawar, and the residual LightGBM in Lahore and Quetta. The gaps between models are small compared with the gap between cities.
- **Category forecasts are useful.** About 72 to 73% of days land in exactly the right EPA category, and 99.5 to 99.9% are within one category, so a wrong forecast is almost always an adjacent category.
- **The 7-day mean is the worst model.** It lags behind a rising trend (bias -7.1) and is the clear loser on every metric.

## Limitations

- One year of data means one smog season. The model is trained on a single previous winter and tested on the start of the next one.
- The best model is picked on the holdout score, so its holdout numbers are slightly optimistic. The final saved model is then retrained on all data including the holdout, so the app's "what happened" comparison on past days is optimistic too.
- Cross-validation folds fall in spring and summer when PM2.5 is low, so they rank settings but say little about winter performance. Some chosen settings sit at the edge of the search grid (Ridge alpha 1000, random forest minimum leaf 20), so a wider grid might choose differently.
- Differences between the top models are small and were not tested for statistical significance.
- Wind, rain and crop-burning data are not used. Sudden clearing or spikes driven by them cannot be anticipated.
- Daily values are medians across monitors, and the monitor network is sparse in some cities. A few days in November have no valid PM2.5 and are missing from the holdout.
- Absolute error favours low-pollution cities. A relative error metric would compare the cities more fairly.

## Conclusion

For next-day PM2.5 in Pakistan's main cities, a simple persistence forecast is hard to beat with one year of data. The tuned machine-learning models match it on average error and edge it out slightly on RMSE, R² and health-category accuracy, but they do not win on the worst days, which are the ones that matter most for health. Random forest is the deployed model because it scored best among the trained models, and its category forecasts are within one EPA category more than 99% of the time.

The more useful lesson is why the gain is small. Daily PM2.5 is dominated by yesterday's level and a strong seasonal build-up, and the remaining variation comes from weather and burning events that this dataset does not include. The most promising next steps are adding wind, rain, boundary-layer height and fire counts, collecting a second winter so models can learn the seasonal cycle instead of seeing it once, using a relative error metric, and testing the differences between models for significance.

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
