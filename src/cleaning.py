"""Cleaning functions for the orders table (Part A)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

MISS_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def load_raw(path="data/orders.csv"):
    # keep_default_na=False keeps the text "NA" until cleaning step 2;
    # genuinely empty cells are still loaded as missing.
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def count_missing(df):
    return int(df[MISS_COLS].isna().sum().sum())


def clean_orders(df, log=None):
    """Apply cleaning steps 1-4 in order; append (step, rows, missing) to log."""
    if log is None:
        log = []
    df = df.copy()
    log.append(("raw file", len(df), count_missing(df)))

    # Cleaning step 1: remove exact duplicate rows, keep first occurrence
    df = df.drop_duplicates(keep="first")
    log.append(("1. remove duplicates", len(df), count_missing(df)))

    # Cleaning step 2: standardise strings
    for col in ["order_ts", "city", "weather", "payment_mode"]:
        df[col] = df[col].str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    log.append(("2. standardise strings", len(df), count_missing(df)))

    # Cleaning step 3: correct types
    value = (df["order_value_inr"].astype(str)
             .str.replace("INR", "", regex=False)
             .str.replace(",", "", regex=False)
             .str.strip())
    df["order_value_inr"] = pd.to_numeric(value).astype(float)

    ts = df["order_ts"].astype(str)
    slash = ts.str.contains("/")
    day_first = pd.to_datetime(ts[slash], format="%d/%m/%Y %H:%M")
    year_first = pd.to_datetime(ts[~slash], format="%Y-%m-%d %H:%M")
    df["order_ts"] = pd.concat([day_first, year_first]).reindex(df.index)
    log.append(("3. correct types", len(df), count_missing(df)))

    # Cleaning step 4: remove impossible values
    # (rows with missing distance are kept: NaN < 0 is False)
    df = df[(df["items"] >= 1) & ~(df["distance_km"] < 0)]
    log.append(("4. remove impossible values", len(df), count_missing(df)))

    return df.reset_index(drop=True)


def check_cleaned(df):
    """Assertion checks that fail loudly."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == CITIES, f"bad cities: {df['city'].unique()}"
    assert (df["items"] >= 1).all(), "items < 1 found"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance found"
    assert df["order_ts"].notna().all(), "unparsed timestamp"
    assert df["order_ts"].min() >= pd.Timestamp("2026-01-01 00:00"), "timestamp too early"
    assert df["order_ts"].max() <= pd.Timestamp("2026-04-30 23:59"), "timestamp too late"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order value not numeric"

NUM_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]

def split_orders(df):
    """80/20 split, seed 42, stratified on cancelled."""
    return train_test_split(df, test_size=0.2, random_state=42,
                            stratify=df["cancelled"])


def iqr_fences(train):
    """IQR fences learned from the TRAINING set only."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def flag_outliers(train, test):
    """Add is_value_outlier (1 = outside the training IQR fences). Rows are kept."""
    lo, hi = iqr_fences(train)
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) |
                                 (d["order_value_inr"] > hi)).astype(int)
    return train, test


def impute_train_test(train, test):
    """Medians (numeric) and mode (weather) come from the training set only."""
    train, test = train.copy(), test.copy()
    medians = train[NUM_IMPUTE].median()
    mode = train["weather"].mode()[0]
    for d in (train, test):
        d[NUM_IMPUTE] = d[NUM_IMPUTE].fillna(medians)
        d["weather"] = d["weather"].fillna(mode)
        assert d[MISS_COLS].isna().sum().sum() == 0, "missing values remain"
    return train, test, medians.to_dict(), mode    