"""Serve the champion pipeline with JSON prediction logs on stdout."""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import sys
import time
from typing import Literal

from fastapi import FastAPI, HTTPException
import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from src.fare_data.cleaning import FEATURES

ROOT = Path(__file__).resolve().parents[1]


class JsonFormatter(logging.Formatter):
    def format(self, record):
        return json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname, "event": record.getMessage(),
            **getattr(record, "event_data", {}),
        }, allow_nan=False)


logger = logging.getLogger("mp196.predictions")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
logger.setLevel(logging.INFO)
logger.propagate = False


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    distance_km: float = Field(..., gt=0, le=45)
    wait_min: float = Field(..., ge=0)
    passengers: int = Field(..., ge=1, le=4)
    hour: int = Field(..., ge=0, le=23)
    luggage_bags: int = Field(..., ge=0)
    fuel_price_rs: float = Field(..., ge=45)
    booking: Literal["street", "app", "stand"]
    zone: Literal["Station Area", "Market", "Outskirts"]


class PredictResponse(BaseModel):
    prediction: float


def create_app(model_path=None, *, model=None):
    """Tests can inject a synthetic fitted pipeline; production loads champion."""
    path = Path(model_path) if model_path else ROOT / "models/model.joblib"

    @asynccontextmanager
    async def lifespan(application):
        application.state.model = model if model is not None else joblib.load(path)
        yield
        application.state.model = None

    application = FastAPI(title="Kochi Auto-Rickshaw Fare", version="1.0", lifespan=lifespan)

    @application.get("/health")
    def health():
        if getattr(application.state, "model", None) is None:
            raise HTTPException(status_code=503, detail="Model unavailable")
        return {"status": "ok"}

    @application.post("/predict", response_model=PredictResponse)
    def predict(request: PredictRequest):
        started = time.perf_counter()
        pipeline = getattr(application.state, "model", None)
        if pipeline is None:
            raise HTTPException(status_code=503, detail="Model unavailable")
        frame = pd.DataFrame([request.model_dump()], columns=FEATURES)
        result = float(pipeline.predict(frame)[0])
        if not math.isfinite(result):
            raise HTTPException(status_code=500, detail="Invalid model output")
        logger.info("prediction", extra={"event_data": {
            "prediction": result,
            "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        }})
        return {"prediction": result}

    return application


app = create_app()
