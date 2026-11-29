# G035 — MP196: Auto-Rickshaw Fare (Kochi)

SCSE3040 MLOps Mini Project  
Batch: 72  
Faculty: Dr. Amit Soni

## Members

| Enrolment number | Member |
|---|---|
| S24CSEU2710 | Saksham Sharma |
| S24CSEU2717 | Amay Kothari |
| S24CSEU2729 | Sanchit Khandelwal |
| S24CSEU2724 | Aniket Yadav |

## Objective

Predict ride fare (`fare_rs`) using information available before payment.
Evaluate predictions using Mean Absolute Error (MAE), measured in rupees.

## Data

Original training and later datasets are tracked with DVC in `data/raw/`.
Do not edit these original files.

## Current progress

- Public GitHub repository created.
- DVC initialized and original datasets tracked.
- Stage 1 data investigation saved in `src/check_data_issues.py`.
- Data findings recorded in `reports/findings.yaml`.

## Reproduce the data investigation

From the repository root, with the Python environment activated:

```bash
python src/inspect_data.py > reports/initial_inspection.txt
python src/check_data_issues.py > reports/data_issue_checks.txt
```

The scripts read the original files without changing them. The receipt field
leaks information available after payment. Station Area waiting times use
seconds (divide by 60 to obtain minutes). Negative bag counts represent missing
values, and booking names have spelling variants. The checks found no exact
duplicate rows, prolonged stuck readings, or isolated tenfold target values.
Cleaning and model training are the next stage.

## Prepare cleaned data

```bash
python -m pip install -r requirements.txt
python -m src.fare_data.prepare
python -m unittest discover -s tests -v
```

Settings are read from `params.yaml`. Generated data is in `data/processed/`
(ignored by Git); `reports/cleaning_summary.json` records counts and hashes.
The numeric missing values must be imputed inside the model's training pipeline.
See [TEAM_HANDOFF.md](TEAM_HANDOFF.md) for setup, data access and remaining roles.

## Training and registry (completed)

V1 was trained using only cleaned original train. Five settings were compared
on the same date split: 794 fitting rows through 25 May and 206 validation rows
from 26 May. The selected Ridge model (`alpha=10`) had validation MAE ₹11.1533;
it was then refitted on all 1,000 cleaned rows. This is a validation result,
not an estimate of performance on later or holdout data.

- `mlflow.db`: six finished runs; every run logs original train SHA-256 and MAE.
- Registered model: `G035_MP196_fare`, version `1`, alias `champion`.
- `models/model.joblib`: complete imputation/encoding/regression pipeline,
  exported by loading the registry champion alias.
- `models/model_metadata.json` and `reports/training_summary.json`: settings,
  validation scores and run IDs. `reports/findings.yaml` has tracking fields.

Initial training command (already run; refuses to register another v1):

```bash
python -m src.fare_model.train
```

View the local tracking database:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Run/model artifact folders used by MLflow are local and ignored by Git. The
committed database preserves tracking/registry metadata; use the committed
`models/model.joblib` to serve or evaluate v1 on another computer. Do not assume
the database's local artifact paths are downloadable from a fresh clone.

## Prediction service (completed)

No original CSVs or MLflow server are needed to start the API:

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for interactive requests, or run:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"distance_km":5,"wait_min":3,"passengers":2,"hour":12,"luggage_bags":1,"fuel_price_rs":100,"booking":"app","zone":"Market"}'
```

Requests use canonical booking names and waiting time in minutes. The schema
rejects distance above 45, fuel price below 45, missing/extra fields and invalid
categories. Predictions return `{"prediction": <fare in rupees>}`. Each valid
prediction produces one JSON log on stdout with prediction and latency, without
logging request data. Startup fails if the saved model cannot be loaded.

```bash
python -m pytest -q
```

Tests build synthetic data and exercise loading a saved pipeline, predictions,
boundary validation, rejected requests, JSON logs and date splitting. No CSVs
are needed. GitHub Actions runs pytest on pushes.

## Docker

```bash
docker build -t mp196-api:1.0 .
docker run --rm -p 8000:8000 mp196-api:1.0
```

The Dockerfile uses Python 3.12 slim and installs pinned dependencies before
copying source. Docker was not available on the development machine, so a
local image build/run has not been verified. CI checks Python 3.12 and 3.13.

## Still required before submission

Monitoring PSI and per-zone errors, v2 retraining/registration and promotion,
final holdout predictions, and monitoring fields in findings remain unfinished.
Every member must review the work, understand it for the viva and submit their
own honest form. These technical changes were made with AI assistance; credit
must reflect actual contributions rather than the earlier proposed allocation.
