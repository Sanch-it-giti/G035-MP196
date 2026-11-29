"""Train v1 using train.csv only: python -m src.fare_model.train.

Compare settings on the same date-based validation split, refit the winner
on all cleaned train, register version 1 and export the champion for the API.
Later and holdout datasets are never used by this training command.
"""

import hashlib
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.metrics import mean_absolute_error

from src.fare_data.cleaning import FEATURES, TARGET, clean_frame
from src.fare_model.pipeline import build_pipeline

ROOT = Path(__file__).resolve().parents[2]


def split_by_date(frame, fraction):
    dates = pd.to_datetime(frame["date"])
    unique_dates = sorted(dates.unique())
    count = int(len(unique_dates) * (1 - fraction))
    if not 0 < count < len(unique_dates):
        raise ValueError("Need distinct training and validation dates")
    boundary = unique_dates[count]
    return frame.loc[dates < boundary], frame.loc[dates >= boundary]


def train():
    config = yaml.safe_load((ROOT / "params.yaml").read_text())
    settings = config["training"]
    raw_path = ROOT / config["data"]["raw_dir"] / "train.csv"
    data_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if data_hash != config["data"]["train_sha256"]:
        raise ValueError("Original training data hash mismatch")
    frame = clean_frame(pd.read_csv(raw_path), source="train", settings=config["cleaning"])
    fitting, validation = split_by_date(frame, settings["validation_date_fraction"])
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    client = MlflowClient()
    name = settings["registered_model_name"]
    if client.search_model_versions(f"name='{name}'"):
        raise RuntimeError("v1 already registered. Use the retraining workflow for v2, not this command.")
    experiment_name = settings["experiment_name"]
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(
            experiment_name, artifact_location=(ROOT / "mlartifacts").as_uri()
        )
    else:
        experiment_id = experiment.experiment_id
    comparisons = []
    for index, candidate in enumerate(settings["settings"], start=1):
        pipeline = build_pipeline(candidate, seed=settings["seed"])
        with mlflow.start_run(experiment_id=experiment_id, run_name=f"candidate_{index}") as run:
            mlflow.log_params({**candidate, "data_sha256": data_hash, "seed": settings["seed"],
                               "fit_rows": len(fitting), "validation_rows": len(validation)})
            mlflow.set_tags({"stage": "selection", "split": "last 20% of distinct train dates"})
            pipeline.fit(fitting[FEATURES], fitting[TARGET])
            mae = float(mean_absolute_error(validation[TARGET], pipeline.predict(validation[FEATURES])))
            mlflow.log_metric("validation_mae", mae)
            comparisons.append({"setting": candidate, "validation_mae": mae, "run_id": run.info.run_id})
            print(f"Candidate {index}: validation MAE = {mae:.4f}", flush=True)
    winner = min(comparisons, key=lambda result: result["validation_mae"])
    pipeline = build_pipeline(winner["setting"], seed=settings["seed"])
    with mlflow.start_run(experiment_id=experiment_id, run_name="v1_full_train_refit") as run:
        mlflow.log_params({**winner["setting"], "data_sha256": data_hash, "seed": settings["seed"],
                           "fit_rows": len(frame), "selection_run_id": winner["run_id"]})
        mlflow.set_tags({"stage": "v1", "metric_provenance": "selection_validation_mae measured before full-data refit"})
        mlflow.log_metric("selection_validation_mae", winner["validation_mae"])
        pipeline.fit(frame[FEATURES], frame[TARGET])
        mlflow.log_metric("training_mae", float(mean_absolute_error(frame[TARGET], pipeline.predict(frame[FEATURES]))))
        example = frame[FEATURES].head(5)
        info = mlflow.sklearn.log_model(
            sk_model=pipeline, name="model", serialization_format="cloudpickle",
            signature=infer_signature(example, pipeline.predict(example)), input_example=example,
        )
        version = mlflow.register_model(info.model_uri, name)
        if str(version.version) != "1":
            raise RuntimeError("Expected initial registry version 1")
        client.set_registered_model_alias(name, "champion", version.version)
        # Export through the registry alias, so the served artifact matches champion.
        champion = mlflow.sklearn.load_model(f"models:/{name}@champion")
        (ROOT / "models").mkdir(exist_ok=True)
        joblib.dump(champion, ROOT / "models/model.joblib")
        summary = {
            "experiment_name": experiment_name, "registered_model_name": name,
            "best_run_id": run.info.run_id, "champion_version": str(version.version),
            "data_sha256": data_hash, "selection": comparisons,
            "selected_setting": winner["setting"], "validation_mae": winner["validation_mae"],
            "fit_rows": len(fitting), "validation_rows": len(validation), "refit_rows": len(frame),
            "last_fit_date": fitting["date"].max(), "first_validation_date": validation["date"].min(),
            "metric_note": "Validation MAE belongs to selection model before refitting on all train rows.",
            "python_artifact": "models/model.joblib",
        }
        (ROOT / "models/model_metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
        (ROOT / "reports/training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        findings_path = ROOT / "reports/findings.yaml"
        findings = yaml.safe_load(findings_path.read_text())
        findings["tracking"] = {key: summary[key] for key in (
            "experiment_name", "best_run_id", "registered_model_name", "champion_version"
        )}
        findings_path.write_text(yaml.safe_dump(findings, sort_keys=False))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    train()
