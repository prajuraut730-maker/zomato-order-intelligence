# Part E: Serving, MLOps and responsible AI

<!-- BEGIN latency -->
## 3. Latency and metrics (200 simulated requests through the test client)

100 requests to /predict/eta and 100 to /predict/cancel-risk, built from random test rows (seed 42). Latency is measured inside the service per request.

| percentile | latency (ms) |
|---|---|
| P50 | 17.4182 |
| P95 | 22.5236 |
| P99 | 24.2712 |

| metric | value |
|---|---|
| total predictions (counter) | 200.0000 |
| total errors (counter) | 0.0000 |
| share flagged in the last 100 cancel-risk predictions (gauge) | 0.1300 |

(Write one sentence in your own words on why the P99 matters more than the average.)

### 20 sample lines of logs/predictions.jsonl (no request bodies, no personal data)

```text
{"timestamp": "2026-12-14T15:33:15.603+00:00", "model_version": "eta-21782890", "endpoint": "/predict/eta", "prediction": 51.18, "confidence": 0.95, "latency_ms": 96.02}
{"timestamp": "2026-12-14T15:33:15.629+00:00", "model_version": "cancel-ad36cd99", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6073, "latency_ms": 23.63}
{"timestamp": "2026-12-14T15:33:15.652+00:00", "model_version": "eta-21782890", "endpoint": "/predict/eta", "prediction": 45.09, "confidence": 0.95, "latency_ms": 14.115}
{"timestamp": "2026-12-14T15:33:15.673+00:00", "model_version": "cancel-ad36cd99", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5055, "latency_ms": 17.011}
{"timestamp": "2026-12-14T15:33:15.693+00:00", "model_version": "eta-21782890", "endpoint": "/predict/eta", "prediction": 48.41, "confidence": 0.95, "latency_ms": 13.567}
{"timestamp": "2026-12-14T15:33:15.714+00:00", "model_version": "cancel-ad36cd99", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5551, "latency_ms": 16.169}
{"timestamp": "2026-12-14T15:33:15.734+00:00", "model_version": "eta-21782890", "endpoint": "/predict/eta", "prediction": 81.57, "confidence": 0.95, "latency_ms": 16.823}
{"timestamp": "2026-12-14T15:33:15.755+00:00", "model_version": "cancel-ad36cd99", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5673, "latency_ms": 16.147}
{"timestamp": "2026-12-14T15:33:15.774+00:00", "model_version": "eta-21782890", "endpoint": "/predict/eta", "prediction": 59.73, "confidence": 0.95, "latency_ms": 14.613}
{"timestamp": "2026-12-14T15:33:15.794+00:00", "model_version": "cancel-ad36cd99", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5562, "latency_ms": 15.888}
{"timestamp": "2026-12-14T15:33:15.812+00:00", "model_version": "eta-21782890", "endpoint": "/predict/eta", "prediction": 50.51, "confidence": 0.95, "latency_ms": 13.442}
{"timestamp": "2026-12-14T15:33:15.830+00:00", "model_version": "cancel-ad36cd99", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.7401, "latency_ms": 14.736}
{"timestamp": "2026-12-14T15:33:15.848+00:00", "model_version": "eta-21782890", "endpoint": "/predict/eta", "prediction": 37.79, "confidence": 0.95, "latency_ms": 13.532}
{"timestamp": "2026-12-14T15:33:15.867+00:00", "model_version": "cancel-ad36cd99", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.6278, "latency_ms": 14.028}
{"timestamp": "2026-12-14T15:33:15.888+00:00", "model_version": "eta-21782890", "endpoint": "/predict/eta", "prediction": 73.87, "confidence": 0.95, "latency_ms": 16.505}
{"timestamp": "2026-12-14T15:33:15.914+00:00", "model_version": "cancel-ad36cd99", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.5616, "latency_ms": 20.887}
{"timestamp": "2026-12-14T15:33:15.936+00:00", "model_version": "eta-21782890", "endpoint": "/predict/eta", "prediction": 32.27, "confidence": 0.95, "latency_ms": 16.005}
{"timestamp": "2026-12-14T15:33:15.958+00:00", "model_version": "cancel-ad36cd99", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.8739, "latency_ms": 16.146}
{"timestamp": "2026-12-14T15:33:15.976+00:00", "model_version": "eta-21782890", "endpoint": "/predict/eta", "prediction": 30.23, "confidence": 0.95, "latency_ms": 14.717}
{"timestamp": "2026-12-14T15:33:15.996+00:00", "model_version": "cancel-ad36cd99", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.7909, "latency_ms": 15.454}
```
<!-- END latency -->

<!-- BEGIN drift -->
## Drift detection

Reference = `data/train.csv` (9,568 rows). KS test and PSI (10 bins on reference quantiles, duplicate edges dropped, 1e-4 added to empty bins; missing values ignored for numeric features; for weather, 'missing' is its own category). Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. prep_time_min is monitored as a data input but is not a model feature (see the leakage register).

### (a) Reference vs data/test.csv (2,392 rows)

| feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0009 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0018 | no drift |
| distance_km | 10 | 0.0142 | 0.8471 | 0.0025 | no drift |
| prep_time_min (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0025 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0007 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear, rain, heavy_rain, missing) | 4 | n/a | n/a | 0.0007 | no drift |

### (b) Reference vs shifted test copy (distance_km + 4; heavy_rain raised from 184 to 598 of 2,392 rows, 414 rows relabelled with seed 42)

| feature | bins used | KS statistic | KS p-value | PSI | flag |
|---|---|---|---|---|---|
| items | 6 | 0.0080 | 0.9996 | 0.0009 | no drift |
| order_value_inr | 10 | 0.0133 | 0.8861 | 0.0018 | no drift |
| distance_km | 10 | 0.6178 | 0.0000 | 4.9036 | significant drift |
| prep_time_min (not a model feature) | 10 | 0.0144 | 0.8324 | 0.0025 | no drift |
| rider_load | 5 | 0.0048 | 1.0000 | 0.0007 | no drift |
| promo_used | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather (clear, rain, heavy_rain, missing) | 4 | n/a | n/a | 0.2326 | significant drift |

(Write your two-sentence retraining rule here, in your own words: which PSI level triggers a review and which triggers retraining, and what else you would check before retraining.)
<!-- END drift -->

<!-- BEGIN responsible -->
## Responsible AI

### (i) Fairness by city (test set, threshold 0.58)

| city | orders | actual cancellations | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1911 | 0.6061 | 0.1629 | 0.2020 |
| Delhi | 450 | 25 | 0.1622 | 0.6000 | 0.1365 | 0.2055 |
| Hyderabad | 426 | 29 | 0.1808 | 0.6552 | 0.1461 | 0.2468 |
| Mumbai | 525 | 29 | 0.1981 | 0.6552 | 0.1714 | 0.1827 |
| Pune | 473 | 41 | 0.1839 | 0.5610 | 0.1481 | 0.2644 |

| measure | value |
|---|---|
| demographic parity difference (max - min selection rate) | 0.0359 |
| equal-opportunity difference (max - min true-positive rate) | 0.0942 |
| selection ratio (min / max selection rate) | 0.8189 |
| flagged (ratio below 0.80)? | no |

(Write your honest interpretation: the numbers of actual cancellations per city are small, so each rate is noisy. Then one mitigation and its trade-off, for example a per-city threshold, which can equalise selection but may raise the total cost.)

### (ii) Privacy: classification of every column and key

| file | column or key | classification | reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | unique key of one transaction; links to a customer |
| orders.csv | customer_id | direct identifier | pseudonymous person key joinable to customers.csv |
| orders.csv | restaurant_id | non-identifying | identifies a business, not a customer |
| orders.csv | order_ts | quasi-identifier | exact time plus city can single out a person's order |
| orders.csv | city | quasi-identifier | coarse location; identifying in combination |
| orders.csv | items | non-identifying | basket size |
| orders.csv | order_value_inr | non-identifying | basket value; extreme values could stand out |
| orders.csv | distance_km | quasi-identifier | proxy for the home location |
| orders.csv | prep_time_min | non-identifying | kitchen time |
| orders.csv | rider_load | non-identifying | rider workload |
| orders.csv | weather | non-identifying | environmental condition |
| orders.csv | payment_mode | non-identifying | payment category, no account details |
| orders.csv | promo_used | non-identifying | promo flag |
| orders.csv | delivery_time_min | non-identifying | model target |
| orders.csv | cancelled | non-identifying | model target |
| orders.csv | refund_issued | non-identifying | outcome flag |
| customers.csv | customer_id | direct identifier | pseudonymous person key |
| customers.csv | city | quasi-identifier | coarse location |
| customers.csv | monthly_orders | quasi-identifier | behavioural pattern, identifying in combination |
| customers.csv | avg_order_value_inr | quasi-identifier | behavioural pattern |
| customers.csv | promo_share | non-identifying | aggregate behaviour |
| customers.csv | late_night_share | non-identifying | aggregate behaviour |
| restaurants.csv | restaurant_id | non-identifying | business key |
| restaurants.csv | cuisine | non-identifying | business attribute |
| restaurants.csv | rating | non-identifying | business attribute |
| restaurants.csv | avg_prep_min | non-identifying | business attribute |
| restaurants.csv | price_tier | non-identifying | business attribute |
| interactions.csv | user_id | direct identifier | pseudonymous panel user key |
| interactions.csv | restaurant_id | non-identifying | business key |
| interactions.csv | rating | quasi-identifier | a person's rating history can re-identify them |
| tickets.csv | ticket_id | direct identifier | record key of one complaint |
| tickets.csv | text | quasi-identifier | free text can contain names, numbers or addresses |
| tickets.csv | category | non-identifying | label |
| anomaly_truth.csv | order_id | direct identifier | transaction key |
| help_center.json | doc_id | non-identifying | policy id |
| help_center.json | text | non-identifying | policy text |
| golden_set.json | question | non-identifying | test question |
| golden_set.json | expected_doc_id | non-identifying | policy id |

(Write in your own words: pseudonymisation replaces direct identifiers with a key that can be reversed by someone who holds the mapping; anonymisation removes the link to a person so that it cannot be reversed. Decision for prediction logs: store no identifiers at all, because the model does not need them. The logger in mlops/monitoring.py already writes only timestamp, model version, endpoint, prediction, confidence and latency.)

### (iv) Human-oversight policy

The lower band edge is the cost-optimal threshold from the Stage 2 sweep (0.58). The upper edge (0.87) is the lowest threshold at or above it where training out-of-fold precision reaches 0.5, so scarce human calls go only to the orders most likely to cancel. Volumes and cancellation rates are from the test set. Costs use only the brief's figures (INR 120 per missed cancellation, INR 15 per flag on an order that would have completed); a human call costs more than INR 15, which the team would have to measure.

| band | risk range | orders per 1,000 | cancellation rate in band | cost per 1,000 orders (INR) |
|---|---|---|---|---|
| no action | p < 0.58 | 816.0535 | 0.0312 | 3060.2007 |
| proactive confirmation message | 0.58 <= p < 0.87 | 168.4783 | 0.1811 | 2069.3980 |
| human support call | p >= 0.87 | 15.4682 | 0.6216 | 87.7926 |

Total cost of this policy on the test set: INR 5217 per 1,000 orders.
<!-- END responsible -->
