"""Preprocessing is fitted with the estimator, never on validation rows."""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.fare_data.cleaning import NUMERIC_FEATURES


def build_pipeline(setting, seed=196):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["booking", "zone"]),
    ])
    options = dict(setting)
    family = options.pop("family")
    if family == "ridge":
        estimator = Ridge(**options)
    elif family == "hist_gradient_boosting":
        estimator = HistGradientBoostingRegressor(random_state=seed, **options)
    elif family == "random_forest":
        estimator = RandomForestRegressor(random_state=seed, n_jobs=1, **options)
    else:
        raise ValueError(f"Unknown estimator family: {family}")
    return Pipeline([("preprocess", preprocessing), ("regressor", estimator)])
