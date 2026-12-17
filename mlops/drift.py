"""Drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI)."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

FEATURES = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = {"prep_time_min"}      # excluded by the leakage register (actual kitchen time is unknown at order time)
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def _psi(expected, actual):
    e = np.where(expected == 0, expected + EPS, expected)     # 1e-4 added to empty bins
    a = np.where(actual == 0, actual + EPS, actual)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref, act):
    """PSI with 10 bins whose edges are reference quantiles. Returns (psi, number of bins actually used)."""
    ref, act = np.asarray(ref, dtype=float), np.asarray(act, dtype=float)
    ref, act = ref[~np.isnan(ref)], act[~np.isnan(act)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))      # duplicate edges are dropped
    inner = edges[1:-1]
    k = len(inner) + 1
    if k == 1:
        return 0.0, 1                                                # a single bin: PSI is 0 by definition
    e = np.bincount(np.searchsorted(inner, ref, side="left"), minlength=k) / len(ref)
    a = np.bincount(np.searchsorted(inner, act, side="left"), minlength=k) / len(act)
    return _psi(e, a), k


def psi_weather(ref, act):
    def shares(s):
        s = s.fillna("missing")
        return np.array([(s == c).mean() for c in WEATHER_CATS])
    return _psi(shares(ref), shares(act)), len(WEATHER_CATS)


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def compare(ref, act):
    rows = []
    for f in FEATURES:
        p, k = psi_numeric(ref[f], act[f])
        ks = ks_2samp(ref[f].dropna(), act[f].dropna())
        name = f + (" (not a model feature)" if f in NOT_MODEL_FEATURES else "")
        rows.append([name, k, float(ks.statistic), float(ks.pvalue), p, flag(p)])
    p, k = psi_weather(ref["weather"], act["weather"])
    rows.append(["weather (clear, rain, heavy_rain, missing)", k, "n/a", "n/a", p, flag(p)])
    return pd.DataFrame(rows, columns=["feature", "bins used", "KS statistic", "KS p-value", "PSI", "flag"])


def shifted_copy(test, seed=42):
    """distance_km + 4; other weather rows relabelled heavy_rain until heavy_rain is exactly 25 percent."""
    s = test.copy().reset_index(drop=True)
    s["distance_km"] = s["distance_km"] + 4
    target = int(round(0.25 * len(s)))
    heavy = (s["weather"] == "heavy_rain").to_numpy()
    need = target - int(heavy.sum())
    idx = np.random.default_rng(seed).choice(np.flatnonzero(~heavy), size=need, replace=False)
    s.loc[idx, "weather"] = "heavy_rain"
    assert int((s["weather"] == "heavy_rain").sum()) == target
    return s, target, int(heavy.sum()), need