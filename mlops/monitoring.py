"""Prediction logging and in-process metrics: a counter, a gauge and a latency distribution."""
import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = "logs/predictions.jsonl"


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.total_predictions = 0              # counter
        self.total_errors = 0                   # counter
        self.recent_flags = deque(maxlen=100)   # source of the gauge: last 100 cancel-risk predictions
        self.latencies_ms = []                  # distribution

    def record(self, latency_ms):
        with self.lock:
            self.total_predictions += 1
            self.latencies_ms.append(float(latency_ms))

    def record_error(self):
        with self.lock:
            self.total_errors += 1

    def record_flag(self, flag):
        with self.lock:
            self.recent_flags.append(int(flag))

    def flagged_share(self):                    # gauge
        with self.lock:
            return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def latency_percentiles(self):
        with self.lock:
            if not self.latencies_ms:
                return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
            p = np.percentile(self.latencies_ms, [50, 95, 99])
        return {"p50": float(p[0]), "p95": float(p[1]), "p99": float(p[2])}

    def reset(self):
        with self.lock:
            self.total_predictions = self.total_errors = 0
            self.recent_flags.clear()
            self.latencies_ms.clear()

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share(), **self.latency_percentiles()}


METRICS = Metrics()


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms):
    """One JSON line per request. Never the request body, personal data or any key."""
    os.makedirs("logs", exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "model_version": model_version, "endpoint": endpoint, "prediction": prediction,
            "confidence": confidence, "latency_ms": round(float(latency_ms), 3)}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
    METRICS.record(latency_ms)