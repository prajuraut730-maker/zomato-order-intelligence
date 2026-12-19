# Verification log

## 1. API checks (tests/api_checks.py)

Command: `PYTHONPATH=. python tests/api_checks.py` (PowerShell: `$env:PYTHONPATH="."; python tests/api_checks.py`)

```text
OK: both saved pipelines start with build_features
OK: GET /, /health, /info return 200
OK: all prediction and support endpoints return 200 for valid input
OK: invalid bodies (items = 0, weather = snow) return 422
OK: API equals offline pipelines on 5 test rows (max abs diff ETA 7.11e-15, cancel 0.00e+00)
OK: prompt-injection attempt is refused: {'input': 'block', 'category': 'prompt_injection'}
All API checks passed.
```

Exit status: 0
## 2. Release gates

Passing run (all three gates pass, exit status 0):

```text
PS> $env:PYTHONPATH="."; python mlops/pipeline_gates.py; echo "exit status: $LASTEXITCODE"
PASS  data-quality gate (9568 rows, minority share 0.065)
PASS  model gate (ETA RMSE 5.569 vs baseline 14.750; cancel PR-AUC 0.336 vs 2 x rate 0.131)
PASS  output gate (labels [0, 1], ETA min 22.0 min)
RELEASE ALLOWED
exit status: 0
```

Deliberately failing run: a copy of the training data in which `distance_km` is constant (3.0):

```text
PS> python -c "import pandas as pd; d=pd.read_csv('data/train.csv'); d['distance_km']=3.0; d.to_csv('logs/train_constant_distance.csv', index=False)"
PS> $env:PYTHONPATH="."; python mlops/pipeline_gates.py --train-path logs/train_constant_distance.csv; echo "exit status: $LASTEXITCODE"
FAIL  data-quality gate
      reason: constant feature(s): distance_km, distance_band
PASS  model gate (ETA RMSE 5.569 vs baseline 14.750; cancel PR-AUC 0.336 vs 2 x rate 0.131)
PASS  output gate (labels [0, 1], ETA min 22.0 min)
RELEASE BLOCKED
exit status: 1

**Why the minority threshold is configurable:** A naturally rare event such as a cancellation (6.5 percent here) legitimately has a small minority share, so a fixed high limit would reject good data; the limit is therefore a parameter (default 5 percent, and this data is only just above it) that should be relaxed for events that are rarer still.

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

P99 matters more than the average because the average hides the slowest requests, and the slowest 1 percent are what some customers actually experience; here P50 is 17.4 ms while P99 is 24.3 ms.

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

## 4. Docker

The Dockerfile uses a slim Python base (python:3.12-slim), sets the working directory /app, copies and installs the requirements before copying the code (so the dependency layer is cached), and starts Uvicorn on port 8000 with host 0.0.0.0. A first build with the full requirements.txt pulled PyTorch and other large packages and was stopped after about 56 minutes, so the image installs requirements-api.txt, the subset the API needs. Later attempts failed with a DNS error (no such host) until DNS servers were set in Docker Desktop's engine settings.

```text
PS> docker build -t zomato-api .
#10 naming to docker.io/library/zomato-api:latest done
#10 unpacking to docker.io/library/zomato-api:latest 0.1s done
#10 DONE 0.9s

PS> docker run -d -p 8000:8000 --name zomato-api zomato-api
e7095d657140416f78bec8f2b95116f45123249719822952dbed6945d6f662b8

PS> docker ps --filter name=zomato-api
CONTAINER ID   IMAGE        COMMAND                  CREATED         STATUS                  PORTS                                         NAMES
e7095d657140   zomato-api   "uvicorn app.main:ap…"   2 seconds ago   Up Less than a second   0.0.0.0:8000->8000/tcp, [::]:8000->8000/tcp   zomato-api

PS> Invoke-RestMethod http://localhost:8000/health
status
------
ok

PS> docker rm -f zomato-api
zomato-api
```

`/support/ask` inside the container is not expected to answer: the Chroma store and the model downloads are not part
of the image, so the endpoint returns the refusal text with `refused: true`.