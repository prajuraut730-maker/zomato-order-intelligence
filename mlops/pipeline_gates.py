"""Release gates: data quality, model quality and output sanity. Exits with status 1 when any gate fails."""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ETA_PATH, CANCEL_PATH, THR_PATH = "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib", "models/cancel_threshold.json"
EXPECTED_FEATURES = {"eta": 30, "cancel": 35}      # width of the preprocessed matrix of each saved pipeline


def _dense(X):
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)


def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def data_gate(train_path, min_minority):
    reasons = []
    train = pd.read_csv(train_path)
    pipes = {"eta": joblib.load(ETA_PATH), "cancel": joblib.load(CANCEL_PATH)}
    for name, pipe in pipes.items():
        X = _dense(pipe[:-1].transform(train))                 # features + the pipeline's own imputation
        if np.isnan(X).any():
            reasons.append(f"{name}: {int(np.isnan(X).sum())} missing values remain after imputation")
        if X.shape[1] != EXPECTED_FEATURES[name]:
            reasons.append(f"{name}: expected {EXPECTED_FEATURES[name]} features, found {X.shape[1]}")
    y = train["cancelled"]
    if set(y.dropna().unique()) != {0, 1}:
        reasons.append(f"cancelled is not binary: values {sorted(y.dropna().unique())[:5]}")
    else:
        share = min(y.mean(), 1 - y.mean())
        if share < min_minority:
            reasons.append(f"minority-class share {share:.3f} is below the required {min_minority:.2f}")
    feats = pipes["eta"].steps[0][1].transform(train)          # output of build_features
    const = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    if const:
        reasons.append("constant feature(s): " + ", ".join(const))
    return reasons, f"{len(train)} rows, minority share {min(y.mean(), 1 - y.mean()):.3f}"


def model_gate():
    reasons = []
    train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
    eta, cancel = joblib.load(ETA_PATH), joblib.load(CANCEL_PATH)
    base = _rmse(test["delivery_time_min"], np.full(len(test), train["delivery_time_min"].mean()))
    rmse = _rmse(test["delivery_time_min"], eta.predict(test))
    if not rmse <= 0.7 * base:
        reasons.append(f"ETA test RMSE {rmse:.3f} is not at least 30% below the baseline {base:.3f}")
    p = cancel.predict_proba(test)[:, 1]
    if np.isnan(p).any():
        reasons.append("cancel-risk probabilities contain NaN")
    else:
        pr, rate = average_precision_score(test["cancelled"], p), test["cancelled"].mean()
        if pr < 2 * rate:
            reasons.append(f"cancel-risk PR-AUC {pr:.3f} is below twice the positive rate {2 * rate:.3f}")
    return reasons, f"ETA RMSE {rmse:.3f} vs baseline {base:.3f}; cancel PR-AUC {pr:.3f} vs 2 x rate {2 * rate:.3f}"


def output_gate():
    reasons = []
    test = pd.read_csv("data/test.csv")
    thr = float(json.load(open(THR_PATH))["threshold"])
    labels = (joblib.load(CANCEL_PATH).predict_proba(test)[:, 1] >= thr).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel-risk labels other than 0 or 1")
    eta_pred = joblib.load(ETA_PATH).predict(test)
    if not (eta_pred > 0).all():
        reasons.append(f"{int((eta_pred <= 0).sum())} ETA predictions are not positive")
    return reasons, f"labels {sorted(set(labels.tolist()))}, ETA min {eta_pred.min():.1f} min"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-path", default="data/train.csv")
    ap.add_argument("--min-minority", type=float, default=0.05,
                    help="minimum minority-class share; configurable because rare events are naturally below 50 percent")
    a = ap.parse_args()
    failed = False
    for name, fn in [("data-quality gate", lambda: data_gate(a.train_path, a.min_minority)),
                     ("model gate", model_gate), ("output gate", output_gate)]:
        reasons, detail = fn()
        if reasons:
            failed = True
            print(f"FAIL  {name}")
            for r in reasons:
                print("      reason:", r)
        else:
            print(f"PASS  {name} ({detail})")
    print("RELEASE BLOCKED" if failed else "RELEASE ALLOWED")
    sys.exit(1 if failed else 0)