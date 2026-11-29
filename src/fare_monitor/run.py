"""Run monitoring, v2 retraining and holdout prediction.

From the repository root, run ``python -m src.fare_monitor.run`` after
restoring the original train.csv and later.csv files into data/raw/.
"""

import hashlib
import json
import math
import shutil
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.metrics import mean_absolute_error

from src.fare_data.cleaning import FEATURES, NUMERIC_FEATURES, TARGET, clean_frame
from src.fare_model.pipeline import build_pipeline
from src.fare_monitor.psi import calculate_psi

ROOT = Path(__file__).resolve().parents[2]
LATER_TRAIN_FRACTION = 0.7
PROMOTION_IMPROVEMENT = 0.08


def split_later_by_date(frame, train_fraction=LATER_TRAIN_FRACTION):
    """Return the date-sorted first portion for training and remaining check."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    ordered = frame.sort_values(["date", "record_id"], kind="mergesort").reset_index(drop=True)
    split_at = int(len(ordered) * train_fraction)
    if not 0 < split_at < len(ordered):
        raise ValueError("Need rows in both later training and check partitions")
    return ordered.iloc[:split_at].copy(), ordered.iloc[split_at:].copy()


def should_promote(v1_mae, v2_mae):
    """Apply the required minimum 8% reduction in check-set MAE."""
    if not math.isfinite(v1_mae) or not math.isfinite(v2_mae) or v1_mae < 0 or v2_mae < 0:
        raise ValueError("MAE values must be finite and non-negative")
    if v1_mae == 0:
        return False
    return v2_mae <= v1_mae * (1 - PROMOTION_IMPROVEMENT)


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_csv(raw_dir, filename, expected_hash=None):
    path = raw_dir / filename
    if expected_hash is not None:
        contents = path.read_bytes()
        actual_hash = hashlib.sha256(contents).hexdigest()
        normalized_hash = hashlib.sha256(contents.replace(b"\r\n", b"\n")).hexdigest()
        if expected_hash not in {actual_hash, normalized_hash}:
            raise ValueError(f"{filename} SHA-256 mismatch")
    return pd.read_csv(path)


def run():
    config = yaml.safe_load((ROOT / "params.yaml").read_text())
    cleaning = config["cleaning"]
    data_config = config["data"]
    training = config["training"]
    raw_dir = ROOT / data_config["raw_dir"]

    cleaning_summary = json.loads((ROOT / "reports/cleaning_summary.json").read_text())
    train_raw = _read_csv(raw_dir, "train.csv", data_config["train_sha256"])
    later_raw = _read_csv(raw_dir, "later.csv", cleaning_summary["raw_sha256"]["later"])
    holdout_raw = _read_csv(
        raw_dir, "holdout_features.csv", cleaning_summary["raw_sha256"]["holdout"]
    )
    train = clean_frame(train_raw, source="train", settings=cleaning)
    later = clean_frame(later_raw, source="later", settings=cleaning)
    holdout = clean_frame(holdout_raw, source="holdout", settings=cleaning)
    if len(holdout) != 250:
        raise ValueError(f"Expected 250 holdout rows, found {len(holdout)}")

    later_fit, check = split_later_by_date(later)
    if len(check) == 0:
        raise ValueError("The later check partition is empty")
    client = MlflowClient(tracking_uri=f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    model_name = training["registered_model_name"]
    versions = client.search_model_versions(f"name='{model_name}'")
    version_numbers = {str(version.version) for version in versions}
    if version_numbers != {"1"}:
        raise RuntimeError(
            f"Expected only registered v1 before this workflow; found {sorted(version_numbers)}"
        )
    aliases = client.get_model_version_by_alias(model_name, "champion")
    if str(aliases.version) != "1":
        raise RuntimeError(f"Expected v1 champion before monitoring, found {aliases.version}")

    v1_path = ROOT / "models/model_v1.joblib"
    champion_path = ROOT / "models/model.joblib"
    v1_model = joblib.load(v1_path if v1_path.exists() else champion_path)

    psi = {
        feature: calculate_psi(train[feature], later[feature], bins=10)
        for feature in NUMERIC_FEATURES
    }
    v1_later_predictions = v1_model.predict(later[FEATURES])
    mae_by_group = {
        zone: float(mean_absolute_error(
            group[TARGET], v1_later_predictions[group.index.to_numpy()]
        ))
        for zone, group in later.groupby("zone", sort=False)
    }
    expected_zones = {"Station Area", "Market", "Outskirts"}
    if set(mae_by_group) != expected_zones:
        raise ValueError(f"Expected zones {sorted(expected_zones)}, found {sorted(mae_by_group)}")
    worst_served_group = max(mae_by_group, key=mae_by_group.get)

    v1_check_mae = float(mean_absolute_error(
        check[TARGET], v1_model.predict(check[FEATURES])
    ))
    metadata = json.loads((ROOT / "models/model_metadata.json").read_text())
    v2_model = build_pipeline(metadata["selected_setting"], seed=training["seed"])
    v2_training = pd.concat([train, later_fit], ignore_index=True)
    v2_model.fit(v2_training[FEATURES], v2_training[TARGET])
    v2_check_mae = float(mean_absolute_error(check[TARGET], v2_model.predict(check[FEATURES])))
    promote = should_promote(v1_check_mae, v2_check_mae)

    v2_experiment_name = f"{training['experiment_name']}_v2"
    v2_experiment = client.get_experiment_by_name(v2_experiment_name)
    if v2_experiment is None:
        v2_experiment_id = client.create_experiment(
            v2_experiment_name,
            artifact_location=(ROOT / "mlartifacts").as_uri(),
        )
    else:
        v2_experiment_id = v2_experiment.experiment_id
    with mlflow.start_run(
        experiment_id=v2_experiment_id, run_name="v2_later_retrain"
    ) as run_info:
        mlflow.log_params({
            **metadata["selected_setting"],
            "seed": training["seed"],
            "data_sha256": _sha256(raw_dir / "train.csv"),
            "original_train_sha256": _sha256(raw_dir / "train.csv"),
            "later_sha256": _sha256(raw_dir / "later.csv"),
            "original_train_rows": len(train),
            "later_fit_rows": len(later_fit),
            "check_rows": len(check),
        })
        mlflow.set_tags({
            "stage": "v2",
            "check_split": "last 30% of later rows sorted by date",
            "promotion_threshold": "at least 8% lower MAE than v1",
        })
        mlflow.log_metrics({
            "v1_check_mae": v1_check_mae,
            "v2_check_mae": v2_check_mae,
            "promoted": int(promote),
        })
        example = v2_training[FEATURES].head(5)
        model_info = mlflow.sklearn.log_model(
            sk_model=v2_model,
            name="model",
            serialization_format="cloudpickle",
            signature=infer_signature(example, v2_model.predict(example)),
            input_example=example,
        )
        registered = mlflow.register_model(model_info.model_uri, model_name)
        if str(registered.version) != "2":
            raise RuntimeError(f"Expected registered v2, got version {registered.version}")

    if not v1_path.exists():
        shutil.copy2(champion_path, v1_path)
    if promote:
        client.set_registered_model_alias(model_name, "champion", registered.version)
        final_model = mlflow.sklearn.load_model(f"models:/{model_name}@champion")
        champion_version = "2"
        decision = "promote"
    else:
        final_model = v1_model
        champion_version = "1"
        decision = "keep"

    joblib.dump(final_model, champion_path)
    holdout_predictions = np.asarray(final_model.predict(holdout[FEATURES]), dtype=float)
    if len(holdout_predictions) != 250 or not np.isfinite(holdout_predictions).all():
        raise ValueError("Champion must produce 250 finite holdout predictions")
    prediction_path = ROOT / "predictions/holdout_predictions.csv"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "record_id": holdout["record_id"],
        "prediction": holdout_predictions,
    }).to_csv(prediction_path, index=False)

    findings_path = ROOT / "reports/findings.yaml"
    findings = yaml.safe_load(findings_path.read_text())
    monitoring = findings["monitoring"]
    monitoring["psi"] = psi
    monitoring["most_drifted_feature"] = max(psi, key=psi.get)
    monitoring["mae_by_group"] = mae_by_group
    monitoring["worst_served_group"] = worst_served_group
    monitoring["mae_v1_on_check"] = v1_check_mae
    monitoring["mae_v2_on_check"] = v2_check_mae
    monitoring["decision"] = decision
    findings["tracking"]["champion_version"] = champion_version
    findings_path.write_text(yaml.safe_dump(findings, sort_keys=False))

    for summary_path in (
        ROOT / "models/model_metadata.json",
        ROOT / "reports/training_summary.json",
    ):
        model_summary = json.loads(summary_path.read_text())
        model_summary.update({
            "champion_version": champion_version,
            "v2_experiment_name": v2_experiment_name,
            "v2_run_id": run_info.info.run_id,
            "v1_check_mae": v1_check_mae,
            "v2_check_mae": v2_check_mae,
            "promotion_decision": decision,
        })
        summary_path.write_text(json.dumps(model_summary, indent=2) + "\n")

    summary = {
        "psi": psi,
        "most_drifted_feature": monitoring["most_drifted_feature"],
        "mae_by_group": mae_by_group,
        "worst_served_group": worst_served_group,
        "v1_check_mae": v1_check_mae,
        "v2_check_mae": v2_check_mae,
        "decision": decision,
        "champion_version": champion_version,
        "v2_experiment_name": v2_experiment_name,
        "v2_run_id": run_info.info.run_id,
        "v2_fit_rows": len(v2_training),
        "later_fit_rows": len(later_fit),
        "check_rows": len(check),
        "holdout_prediction_rows": len(holdout_predictions),
        "holdout_predictions": "predictions/holdout_predictions.csv",
    }
    (ROOT / "reports/monitoring_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    run()
