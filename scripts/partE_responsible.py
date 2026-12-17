import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.utils import md_table, write_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
pipe = joblib.load("models/cancel_pipeline.joblib")
thr = float(json.load(open("models/cancel_threshold.json"))["threshold"])
y = test["cancelled"].to_numpy()
p = pipe.predict_proba(test)[:, 1]
pred = (p >= thr).astype(int)

# ================= (i) fairness by city =================
rows = []
for c in sorted(test["city"].unique()):
    m = (test["city"] == c).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y[m], pred[m], labels=[0, 1]).ravel()
    rows.append([c, int(m.sum()), int(y[m].sum()), pred[m].mean(),
                 tp / (tp + fn) if tp + fn else float("nan"), fp / (fp + tn) if fp + tn else float("nan"),
                 tp / (tp + fp) if tp + fp else float("nan")])
fair = pd.DataFrame(rows, columns=["city", "orders", "actual cancellations", "selection rate",
                                   "true-positive rate", "false-positive rate", "precision"])
sel, tpr = fair["selection rate"], fair["true-positive rate"]
dpd, eod, ratio = float(sel.max() - sel.min()), float(tpr.max() - tpr.min()), float(sel.min() / sel.max())
print(fair.to_string(index=False))
print(f"Demographic parity difference {dpd:.4f} | equal-opportunity difference {eod:.4f} | selection ratio {ratio:.4f}")
meas = pd.DataFrame([["demographic parity difference (max - min selection rate)", dpd],
                     ["equal-opportunity difference (max - min true-positive rate)", eod],
                     ["selection ratio (min / max selection rate)", ratio],
                     ["flagged (ratio below 0.80)?", "yes" if ratio < 0.8 else "no"]], columns=["measure", "value"])

# ================= (ii) privacy: every column of every generated file =================
P = {
 "orders.csv": {
  "order_id": ("direct identifier", "unique key of one transaction; links to a customer"),
  "customer_id": ("direct identifier", "pseudonymous person key joinable to customers.csv"),
  "restaurant_id": ("non-identifying", "identifies a business, not a customer"),
  "order_ts": ("quasi-identifier", "exact time plus city can single out a person's order"),
  "city": ("quasi-identifier", "coarse location; identifying in combination"),
  "items": ("non-identifying", "basket size"),
  "order_value_inr": ("non-identifying", "basket value; extreme values could stand out"),
  "distance_km": ("quasi-identifier", "proxy for the home location"),
  "prep_time_min": ("non-identifying", "kitchen time"),
  "rider_load": ("non-identifying", "rider workload"),
  "weather": ("non-identifying", "environmental condition"),
  "payment_mode": ("non-identifying", "payment category, no account details"),
  "promo_used": ("non-identifying", "promo flag"),
  "delivery_time_min": ("non-identifying", "model target"),
  "cancelled": ("non-identifying", "model target"),
  "refund_issued": ("non-identifying", "outcome flag")},
 "customers.csv": {
  "customer_id": ("direct identifier", "pseudonymous person key"),
  "city": ("quasi-identifier", "coarse location"),
  "monthly_orders": ("quasi-identifier", "behavioural pattern, identifying in combination"),
  "avg_order_value_inr": ("quasi-identifier", "behavioural pattern"),
  "promo_share": ("non-identifying", "aggregate behaviour"),
  "late_night_share": ("non-identifying", "aggregate behaviour")},
 "restaurants.csv": {
  "restaurant_id": ("non-identifying", "business key"), "cuisine": ("non-identifying", "business attribute"),
  "rating": ("non-identifying", "business attribute"), "avg_prep_min": ("non-identifying", "business attribute"),
  "price_tier": ("non-identifying", "business attribute")},
 "interactions.csv": {
  "user_id": ("direct identifier", "pseudonymous panel user key"),
  "restaurant_id": ("non-identifying", "business key"),
  "rating": ("quasi-identifier", "a person's rating history can re-identify them")},
 "tickets.csv": {
  "ticket_id": ("direct identifier", "record key of one complaint"),
  "text": ("quasi-identifier", "free text can contain names, numbers or addresses"),
  "category": ("non-identifying", "label")},
 "anomaly_truth.csv": {"order_id": ("direct identifier", "transaction key")},
 "help_center.json": {"doc_id": ("non-identifying", "policy id"), "text": ("non-identifying", "policy text")},
 "golden_set.json": {"question": ("non-identifying", "test question"), "expected_doc_id": ("non-identifying", "policy id")},
}
priv_rows = []
for f, cols in P.items():
    if f.endswith(".csv"):
        actual = list(pd.read_csv(f"data/{f}", nrows=0).columns)
    else:
        actual = list(json.load(open(f"data/{f}", encoding="utf-8"))[0].keys())
    assert set(actual) == set(cols), f"{f}: columns {actual} are not all classified"
    for c in actual:
        priv_rows.append([f, c, cols[c][0], cols[c][1]])
priv = pd.DataFrame(priv_rows, columns=["file", "column or key", "classification", "reason"])
print("Privacy table rows:", len(priv))

# ================= (iv) human-oversight bands from the Stage 2 cost sweep =================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = cross_val_predict(clone(pipe), train, train["cancelled"], cv=skf, method="predict_proba")[:, 1]
ytr = train["cancelled"].to_numpy()
cands = [t for t in np.round(np.arange(thr, 0.9501, 0.01), 2) if (oof >= t).sum() > 0 and ytr[oof >= t].mean() >= 0.5]
t_call = float(min(cands)) if cands else 0.95
print(f"Band thresholds: no action below {thr:.2f}; message {thr:.2f} to {t_call:.2f}; human call from {t_call:.2f}")
bands = [("no action", p < thr, "none"), ("proactive confirmation message", (p >= thr) & (p < t_call), "message"),
         ("human support call", p >= t_call, "call")]
orows, total_cost = [], 0.0
for name, mask, kind in bands:
    n, canc = int(mask.sum()), int(y[mask].sum())
    cost = (120 * canc if kind == "none" else 15 * (n - canc)) / len(y) * 1000
    total_cost += cost
    orows.append([name, f"{'p < ' + str(thr) if kind == 'none' else ('p >= ' + str(t_call) if kind == 'call' else str(thr) + ' <= p < ' + str(t_call))}",
                  n / len(y) * 1000, canc / n if n else float("nan"), cost])
over = pd.DataFrame(orows, columns=["band", "risk range", "orders per 1,000", "cancellation rate in band",
                                    "cost per 1,000 orders (INR)"])
print(over.to_string(index=False), "| total", round(total_cost, 1))

text = ["## Responsible AI", "",
        f"### (i) Fairness by city (test set, threshold {thr:.2f})", "", md_table(fair), "", md_table(meas), "",
        "(Write your honest interpretation: the numbers of actual cancellations per city are small, so each rate is "
        "noisy. Then one mitigation and its trade-off, for example a per-city threshold, which can equalise "
        "selection but may raise the total cost.)", "",
        "### (ii) Privacy: classification of every column and key", "", md_table(priv), "",
        "(Write in your own words: pseudonymisation replaces direct identifiers with a key that can be reversed by "
        "someone who holds the mapping; anonymisation removes the link to a person so that it cannot be reversed. "
        "Decision for prediction logs: store no identifiers at all, because the model does not need them. The logger "
        "in mlops/monitoring.py already writes only timestamp, model version, endpoint, prediction, confidence and latency.)", "",
        "### (iv) Human-oversight policy", "",
        f"The lower band edge is the cost-optimal threshold from the Stage 2 sweep ({thr:.2f}). The upper edge "
        f"({t_call:.2f}) is the lowest threshold at or above it where training out-of-fold precision reaches 0.5, so "
        "scarce human calls go only to the orders most likely to cancel. Volumes and cancellation rates are from the "
        "test set. Costs use only the brief's figures (INR 120 per missed cancellation, INR 15 per flag on an order that "
        "would have completed); a human call costs more than INR 15, which the team would have to measure.", "",
        md_table(over), "", f"Total cost of this policy on the test set: INR {total_cost:.0f} per 1,000 orders.", ""]
write_section(REPORT, "responsible", "\n".join(text))
print("Section written to", REPORT)