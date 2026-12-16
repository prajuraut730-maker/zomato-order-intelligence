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
