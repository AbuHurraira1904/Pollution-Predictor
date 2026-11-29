import numpy as np
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import NUMERIC

SEED = 42

LGBM_GRID = {
    "num_leaves": [4, 8, 16],
    "max_depth": [3, 4, 6],
    "min_child_samples": [20, 40, 80],
    "learning_rate": [0.03, 0.05, 0.1],
    "n_estimators": [150, 300],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0, 1, 10],
}

GRIDS = {
    "Ridge": {"alpha": [0.1, 1, 10, 100, 1000]},
    "Random forest": {
        "n_estimators": [300],
        "max_depth": [6, 10, None],
        "min_samples_leaf": [3, 8, 20],
        "max_features": [0.5, 1.0],
    },
    "LightGBM": LGBM_GRID,
    "LightGBM (residual)": LGBM_GRID,
}


class Persistence(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["pm25_t0"].to_numpy()


class WeekMean(BaseEstimator, RegressorMixin):
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X["pm25_roll7"].fillna(X["pm25_t0"]).to_numpy()


class Residual(BaseEstimator, RegressorMixin):
    def __init__(self, base=None):
        self.base = base

    def fit(self, X, y):
        self.model_ = clone(self.base).fit(X, np.asarray(y) - X["pm25_t0"].to_numpy())
        return self

    def predict(self, X):
        return self.model_.predict(X) + X["pm25_t0"].to_numpy()


def preprocessor(cities, scale):
    numeric = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if scale:
        numeric.append(StandardScaler())
    return ColumnTransformer([
        ("num", make_pipeline(*numeric), NUMERIC),
        ("city", OneHotEncoder(categories=[list(cities)], handle_unknown="ignore"), ["city"]),
    ])


def lightgbm(params):
    return LGBMRegressor(subsample=0.8, subsample_freq=1, random_state=SEED, verbose=-1, **params)


def build(name, params, cities):
    if name == "Persistence":
        return Persistence()
    if name == "7-day mean":
        return WeekMean()
    if name == "Ridge":
        return make_pipeline(preprocessor(cities, scale=True), Ridge(**params))
    if name == "Random forest":
        forest = RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)
        return make_pipeline(preprocessor(cities, scale=False), forest)
    if name == "LightGBM":
        return lightgbm(params)
    if name == "LightGBM (residual)":
        return Residual(lightgbm(params))
    raise ValueError(f"unknown model {name}")


def candidates(grid, n):
    if not grid:
        return [{}]
    options = list(ParameterGrid(grid))
    if len(options) <= n:
        return options
    return list(ParameterSampler(grid, n, random_state=SEED))


def forecast(model, X):
    return np.clip(model.predict(X), 0, None)
