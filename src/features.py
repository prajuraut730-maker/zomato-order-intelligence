"""Feature engineering shared by training and serving (Part B and Part E)."""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RESTAURANTS_PATH = "data/restaurants.csv"
DIST_CUTS = (2.0, 5.0)   # km: short < 2, medium 2 to < 5, long >= 5

NUM_COLS = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used",
            "hour_sin", "hour_cos", "peak", "rating", "avg_prep_min", "price_tier",
            "rest_freq", "dist_x_rain"]
CAT_COLS = ["city", "weather", "payment_mode", "cuisine", "distance_band"]


@lru_cache(maxsize=1)
def _restaurants():
    cols = ["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]
    return pd.read_csv(RESTAURANTS_PATH)[cols]


def build_features(df, freq_counts):
    """Raw order rows -> model features. No target or outcome column is used."""
    df = df.reset_index(drop=True)
    d = df.merge(_restaurants(), on="restaurant_id", how="left")   # (a) join restaurants
    hour = pd.to_datetime(d["order_ts"]).dt.hour                   # (b) hour and peak flag
    peak = ((hour >= 19) & (hour <= 21)).astype(int)
    dist = d["distance_km"]
    weather = d["weather"].astype(object)
    rainy = weather.isin(["rain", "heavy_rain"]).astype(int)
    band = np.select([dist.isna(), dist < DIST_CUTS[0], dist < DIST_CUTS[1]],
                     ["unknown", "short", "medium"], default="long")   # binned feature
    out = pd.DataFrame({
        "items": d["items"], "order_value_inr": d["order_value_inr"],
        "distance_km": dist, "rider_load": d["rider_load"], "promo_used": d["promo_used"],
        "hour_sin": np.sin(2 * np.pi * hour / 24),                 # (c) cyclical hour
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "peak": peak,
        "rating": d["rating"], "avg_prep_min": d["avg_prep_min"], "price_tier": d["price_tier"],
        "rest_freq": d["restaurant_id"].map(freq_counts).fillna(0).astype(float),  # (d)
        "dist_x_rain": dist * rainy,                               # (e) interaction
        "city": d["city"].astype(object), "weather": weather,
        "payment_mode": d["payment_mode"].astype(object),
        "cuisine": d["cuisine"].astype(object),
        "distance_band": pd.Series(band, dtype=object),
    })
    return out[NUM_COLS + CAT_COLS]


def get_freq_counts(train):
    """{restaurant_id: number of training orders}; uses no target."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().items()}


def make_preprocessor(linear):
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(drop="first" if linear else None,
                                             handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUM_COLS), ("cat", cat, CAT_COLS)])


def make_pipeline(model, freq_counts, linear):
    """build_features is ALWAYS the first step; counts travel inside the pipeline."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
        ("model", model),
    ])


def load_split():
    return pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")


def eta_validation_split(train):
    """The ONE ETA validation split (80/20, seed 42), reused everywhere."""
    return train_test_split(train, test_size=0.2, random_state=42)