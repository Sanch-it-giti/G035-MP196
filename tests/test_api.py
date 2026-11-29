"""Exercise real preprocessing and HTTP validation using only synthetic rows."""

import io
import json
import logging
import math

from fastapi.testclient import TestClient
import joblib
import pandas as pd
import pytest

from app.main import JsonFormatter, PredictRequest, create_app
from src.fare_data.cleaning import FEATURES
from src.fare_model.pipeline import build_pipeline

REQUEST = dict(distance_km=5.0, wait_min=3.0, passengers=2, hour=12,
               luggage_bags=1, fuel_price_rs=100.0, booking="app", zone="Market")


@pytest.fixture
def pipeline():
    rows = [{**REQUEST, "distance_km": float(index + 1),
             "luggage_bags": float("nan") if index == 0 else 1,
             "booking": ["app", "street", "stand"][index % 3]} for index in range(12)]
    return build_pipeline({"family": "ridge", "alpha": 1.0}).fit(
        pd.DataFrame(rows)[FEATURES], [40 + 12 * row["distance_km"] for row in rows]
    )


def test_load_saved_pipeline_health_and_prediction(pipeline, tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump(pipeline, path)
    expected = float(pipeline.predict(pd.DataFrame([REQUEST])[FEATURES])[0])
    with TestClient(create_app(path)) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post("/predict", json=REQUEST)
        assert response.status_code == 200
        assert response.json()["prediction"] == pytest.approx(expected)


def test_committed_champion_serves_without_original_csvs():
    # Also exercises cross-version loading in the Python 3.12/3.13 CI matrix.
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        response = client.post("/predict", json=REQUEST)
        assert response.status_code == 200
        assert math.isfinite(response.json()["prediction"])


@pytest.mark.parametrize("changes", [
    {"distance_km": 45.01}, {"fuel_price_rs": 44.99}, {"hour": 24},
    {"passengers": 0}, {"booking": "invalid"}, {"record_id": "extra"},
    {"luggage_bags": -1}, {"distance_km": "NaN"},
])
def test_bad_request_never_reaches_model(changes):
    class MustNotPredict:
        def predict(self, frame):
            raise AssertionError("Invalid request reached model")

    with TestClient(create_app(model=MustNotPredict())) as client:
        assert client.post("/predict", json={**REQUEST, **changes}).status_code == 422


def test_required_fields_and_exact_boundaries(pipeline):
    assert set(PredictRequest.model_fields) == set(FEATURES)
    with TestClient(create_app(model=pipeline)) as client:
        assert client.post("/predict", json={**REQUEST, "distance_km": 45, "fuel_price_rs": 45}).status_code == 200
        for field in FEATURES:
            payload = {key: value for key, value in REQUEST.items() if key != field}
            assert client.post("/predict", json=payload).status_code == 422


def test_prediction_json_log_excludes_request_details(pipeline):
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    logger = logging.getLogger("mp196.predictions")
    logger.addHandler(handler)
    try:
        with TestClient(create_app(model=pipeline)) as client:
            client.post("/predict", json=REQUEST)
        lines = stream.getvalue().splitlines()
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["event"] == "prediction"
        assert entry["latency_ms"] >= 0
        assert not set(REQUEST).intersection(entry)
    finally:
        logger.removeHandler(handler)
