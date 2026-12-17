import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, mean_absolute_error, r2_score

from src.utils import md_table, sha256_file

np.random.seed(42)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
os.makedirs("docs", exist_ok=True)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


# ================= ETA =================
eta = joblib.load("models/eta_pipeline.joblib")
pred = eta.predict(test)
y = test["delivery_time_min"].to_numpy()
base = rmse(y, np.full(len(y), train["delivery_time_min"].mean()))
res = y - pred
d = test["distance_km"]
seg = []
for c in sorted(test.city.unique()):
    m = (test.city == c).to_numpy()
    seg.append([f"city: {c}", int(m.sum()), rmse(y[m], pred[m])])
for name, m in [("distance < 2 km", d < 2), ("distance 2 to < 5 km", (d >= 2) & (d < 5)),
                ("distance >= 5 km", d >= 5), ("distance missing", d.isna())]:
    m = m.to_numpy()
    seg.append([name, int(m.sum()), rmse(y[m], pred[m])])
seg = pd.DataFrame(seg, columns=["segment", "orders", "RMSE (min)"])
overall = pd.DataFrame([["RMSE (min)", rmse(y, pred)], ["MAE (min)", mean_absolute_error(y, pred)],
                        ["R-squared", r2_score(y, pred)], ["baseline RMSE (train mean)", base],
                        ["reduction vs baseline (%)", 100 * (1 - rmse(y, pred) / base)]], columns=["metric", "test set"])
eta_card = f"""# Model card: delivery-time (ETA) model

## Intended use
Shows a customer an estimated delivery time in minutes when an order is placed. It should be presented as a range,
not as a single promise. It is not meant for rider payments, penalties or any decision about people.

## Model
Scikit-learn pipeline saved as `models/eta_pipeline.joblib` (SHA-256 `{sha256_file('models/eta_pipeline.joblib')}`).
First step `build_features`; then imputation, scaling and one-hot encoding; then the model chosen by lowest
cross-validated RMSE (see `experiments/experiment_log.csv`, FINAL row).

## Training data
Synthetic orders (seed 2026), cleaned and split in Part A: {len(train):,} training orders; the test set
({len(test):,} orders) was used once for the final figures. All preprocessing statistics come from the training set.
No real customer data is involved.

## Metrics, overall (test set)
{md_table(overall)}

## Metrics by segment (test set)
{md_table(seg)}

## Limitations
- The synthetic ETA is close to a linear formula plus noise, so results will not transfer to real traffic and kitchens.
- Error grows with distance, and orders with missing distance are the least reliable segment (RMSE far above the overall figure).
- Weather and rider load are taken as given at order time; sudden changes after ordering are not modelled.
- The model file must never be loaded from an untrusted source, because unpickling can run code.

## Ethical considerations
The model uses no personal attributes, but city and restaurant attributes could act as proxies. Estimates that are
too optimistic mislead customers, so a range is shown instead of one number. Performance by city should be monitored.
"""
open("docs/model_card_eta.md", "w", encoding="utf-8").write(eta_card)

# ================= cancellation risk =================
cancel = joblib.load("models/cancel_pipeline.joblib")
thr = float(json.load(open("models/cancel_threshold.json"))["threshold"])
yc = test["cancelled"].to_numpy()
p = cancel.predict_proba(test)[:, 1]
fl = (p >= thr).astype(int)


def cost(yv, fv):
    fn = int(((yv == 1) & (fv == 0)).sum()); fp = int(((yv == 0) & (fv == 1)).sum())
    return (120 * fn + 15 * fp) / len(yv) * 1000


tn, fp, fn, tp = confusion_matrix(yc, fl, labels=[0, 1]).ravel()
ov = pd.DataFrame([["positive rate (test)", yc.mean()], ["PR-AUC", average_precision_score(yc, p)],
                   [f"recall at threshold {thr:.2f}", tp / (tp + fn)], [f"precision at threshold {thr:.2f}", tp / (tp + fp)],
                   ["cost, INR per 1,000 orders", cost(yc, fl)], ["cost at threshold 0.50, INR per 1,000 orders", cost(yc, (p >= 0.5).astype(int))],
                   ["cost if nothing is flagged, INR per 1,000 orders", cost(yc, np.zeros_like(yc))]], columns=["metric", "test set"])
rows = []
for c in sorted(test.city.unique()):
    m = (test.city == c).to_numpy()
    t_, f_, n_, p_ = confusion_matrix(yc[m], fl[m], labels=[0, 1]).ravel()[[3, 1, 2, 0]] if False else (None,) * 4
    tn_, fp_, fn_, tp_ = confusion_matrix(yc[m], fl[m], labels=[0, 1]).ravel()
    rows.append([c, int(m.sum()), int(yc[m].sum()), fl[m].mean(), tp_ / (tp_ + fn_), tp_ / (tp_ + fp_) if tp_ + fp_ else float("nan"), cost(yc[m], fl[m])])
seg_c = pd.DataFrame(rows, columns=["city", "orders", "actual cancellations", "selection rate", "recall", "precision", "cost per 1,000"])
card = f"""# Model card: cancellation-risk model

## Intended use
Flags orders that are likely to be cancelled at order time, so operations can send a confirmation message or
make a call. It supports staff; it must not be used to refuse service to a customer or to penalise anyone.

## Model
Scikit-learn pipeline saved as `models/cancel_pipeline.joblib` (SHA-256 `{sha256_file('models/cancel_pipeline.joblib')}`),
first step `build_features`, final model an XGBoost classifier with `scale_pos_weight`. The decision threshold
({thr:.2f}) was chosen by business cost on training out-of-fold predictions (missed cancellation INR 120, unnecessary
flag INR 15) and is stored in `models/cancel_threshold.json`.

## Training data
Synthetic orders (seed 2026): {len(train):,} training orders with {int(train.cancelled.sum())} cancellations
({train.cancelled.mean():.1%}); {len(test):,} test orders. Leaky columns (`refund_issued`, `delivery_time_min`) are excluded.

## Metrics, overall (test set)
{md_table(ov)}

## Metrics by segment (test set)
{md_table(seg_c)}

## Limitations
- Cancellations are rare and only weakly predictable here: PR-AUC is about 0.34 against a no-skill 0.066, so most flags are false alarms.
- Per-city results rest on 25 to 41 cancellations each and are noisy.
- Probabilities from a class-weighted model are inflated, so they are not true cancellation chances.
- A neural challenger (Stage 3) did not beat this model; it was not selected.

## Ethical considerations
A flag must lead only to a confirmation message or a support call, never to a worse offer or a refusal. Selection
rates by city are monitored (selection ratio {seg_c['selection rate'].min() / seg_c['selection rate'].max():.2f}, 0.80 is the flag line). Prediction logs
store no identifiers. The model file must never be loaded from an untrusted source.
"""
open("docs/model_card_cancel_risk.md", "w", encoding="utf-8").write(card)
print("Wrote docs/model_card_eta.md and docs/model_card_cancel_risk.md")