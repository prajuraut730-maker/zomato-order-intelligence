import json
import os

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import METRICS, LOG_PATH
from src.utils import md_table, write_section

np.random.seed(42)
USED = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
        "rider_load", "weather", "payment_mode", "promo_used"]
INT = ["restaurant_id", "items", "rider_load", "promo_used"]
if os.path.exists(LOG_PATH):
    os.remove(LOG_PATH)                      # so the sample lines come from this run only

test = pd.read_csv("data/test.csv").dropna(subset=USED).sample(200, random_state=42)
payloads = []
for rec in test[USED].to_dict("records"):
    for k in INT:
        rec[k] = int(rec[k])
    rec["order_value_inr"], rec["distance_km"] = float(rec["order_value_inr"]), float(rec["distance_km"])
    payloads.append(rec)

with TestClient(app) as client:
    METRICS.reset()
    for i, pl in enumerate(payloads):        # 100 ETA and 100 cancel-risk requests
        path = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
        assert client.post(path, json=pl).status_code == 200

snap = METRICS.snapshot()
lines = open(LOG_PATH, encoding="utf-8").read().splitlines()
expected = {"timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms"}
assert len(lines) == 200 and all(set(json.loads(l)) == expected for l in lines)   # no request body, no personal data
sample = lines[:20]
print(json.dumps(snap, indent=1))

lat = pd.DataFrame([["P50", snap["p50"]], ["P95", snap["p95"]], ["P99", snap["p99"]]],
                   columns=["percentile", "latency (ms)"])
met = pd.DataFrame([["total predictions (counter)", snap["total_predictions"]],
                    ["total errors (counter)", snap["total_errors"]],
                    ["share flagged in the last 100 cancel-risk predictions (gauge)", round(snap["flagged_share_last_100"], 3)]],
                   columns=["metric", "value"])
text = ["## 3. Latency and metrics (200 simulated requests through the test client)", "",
        "100 requests to /predict/eta and 100 to /predict/cancel-risk, built from random test rows (seed 42). "
        "Latency is measured inside the service per request.", "", md_table(lat), "", md_table(met), "",
        "(Write one sentence in your own words on why the P99 matters more than the average.)", "",
        "### 20 sample lines of logs/predictions.jsonl (no request bodies, no personal data)", "",
        "```text", *sample, "```"]
for path in ["docs/verification_log.md", "reports/partE_serving_and_responsible_ai.md"]:
    write_section(path, "latency", "\n".join(text))
print("Sections written")