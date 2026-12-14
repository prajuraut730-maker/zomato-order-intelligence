"""FastAPI service: serves the Part B models and the Part D assistant."""
import json
import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from guardrails.input_guard import guard_input
from guardrails.output_guard import mask_output
from mlops.monitoring import METRICS, log_prediction
from src.features import CAT_COLS, NUM_COLS
from src.utils import sha256_file

ETA_PATH, CANCEL_PATH, THR_PATH = "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib", "models/cancel_threshold.json"
ETA_TYPICAL_ERROR_MIN = 5.57    # test RMSE from the Stage 1 report, used only to show a range around the estimate


@asynccontextmanager
async def lifespan(app):
    """Models are loaded once at start-up. Both pipelines start with build_features, so serving cannot drift."""
    app.state.eta = joblib.load(ETA_PATH)
    app.state.cancel = joblib.load(CANCEL_PATH)
    app.state.threshold = float(json.load(open(THR_PATH))["threshold"])
    app.state.eta_version = "eta-" + sha256_file(ETA_PATH)[:8]
    app.state.cancel_version = "cancel-" + sha256_file(CANCEL_PATH)[:8]
    yield


app = FastAPI(title="Zomato Order Intelligence API", lifespan=lifespan)


class OrderIn(BaseModel):
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: str = Field(description="order time, e.g. 2026-03-14 19:23")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=100)
    rider_load: int = Field(ge=0, le=50)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def valid_ts(cls, v):
        datetime.fromisoformat(v)      # raises ValueError (HTTP 422) when it is not a timestamp
        return v


class SupportIn(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def _frame(req):
    return pd.DataFrame([req.model_dump()])


@app.get("/")
def root():
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"name": "ETA regression pipeline", "version": app.state.eta_version},
                       "cancel_risk": {"name": "cancellation-risk pipeline", "version": app.state.cancel_version,
                                       "threshold": app.state.threshold}},
            "request_fields": list(OrderIn.model_fields),
            "engineered_numeric_features": NUM_COLS, "engineered_categorical_features": CAT_COLS}


@app.post("/predict/eta")
def predict_eta(req: OrderIn):
    t0 = time.perf_counter()
    try:
        eta = float(app.state.eta.predict(_frame(req))[0])
    except Exception:
        METRICS.record_error()
        raise HTTPException(status_code=500, detail="prediction failed")
    ms = (time.perf_counter() - t0) * 1000
    half = 1.96 * ETA_TYPICAL_ERROR_MIN
    log_prediction("/predict/eta", app.state.eta_version, round(eta, 2), 0.95, ms)
    return {"eta_minutes": eta, "eta_low": eta - half, "eta_high": eta + half,
            "model_version": app.state.eta_version}


@app.post("/predict/cancel-risk")
def predict_cancel(req: OrderIn):
    t0 = time.perf_counter()
    try:
        p = float(app.state.cancel.predict_proba(_frame(req))[0, 1])
    except Exception:
        METRICS.record_error()
        raise HTTPException(status_code=500, detail="prediction failed")
    flag = int(p >= app.state.threshold)
    METRICS.record_flag(flag)
    ms = (time.perf_counter() - t0) * 1000
    log_prediction("/predict/cancel-risk", app.state.cancel_version, flag, round(max(p, 1 - p), 4), ms)
    return {"cancel_probability": p, "flag": flag, "threshold": app.state.threshold,
            "model_version": app.state.cancel_version}


@app.post("/support/ask")
def support_ask(req: SupportIn):
    t0 = time.perf_counter()
    try:
        g = guard_input(req.question)
        if g["decision"] != "allow":
            body = {"answer": g["message"], "refused": g["decision"] == "block", "sources": [],
                    "guardrails": {"input": g["decision"], "category": g["category"]}}
            sim, label = 0.0, "blocked" if g["decision"] == "block" else "supportive_message"
        else:
            from app.assistant import answer, guard_threshold      # loaded on first use, then kept in memory
            r = answer(req.question)
            text, actions = mask_output(r["answer"])
            body = {"answer": text, "refused": r["refused"], "sources": r["sources"],
                    "guardrails": {"input": "allow", "category": "none",
                                   "similarity_threshold": guard_threshold(),
                                   "top_similarity": r["top_similarity"], "output_actions": actions}}
            sim, label = r["top_similarity"], "refused" if r["refused"] else "answered"
    except Exception:
        METRICS.record_error()
        raise HTTPException(status_code=500, detail="support request failed")
    ms = (time.perf_counter() - t0) * 1000
    log_prediction("/support/ask", "assistant-1", label, round(float(sim), 4), ms)   # the question text is never logged
    return body