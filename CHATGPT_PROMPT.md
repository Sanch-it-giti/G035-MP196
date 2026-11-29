# Regular ChatGPT Prompt

I am Saksham, a member of Group G035, working on SCSE3040 MLOps mini project MP196: Auto-Rickshaw Fare (Kochi).

I am using regular ChatGPT, **NOT Codex**. Guide me through completing the remaining work on my own computer. Do not assume you can access my terminal, repository, or local files. Give one step at a time, explain the code, and wait for my output before continuing. Use code blocks with plain commands, not Markdown-formatted URLs inside commands.

Repository:

https://github.com/Sanch-it-giti/G035-MP196

Read the attached problem and handbook first. The handbook limits AI to tutoring, so help me understand and implement the work myself. Never fabricate results, run IDs, contributions, or successful checks.

## Current project

- Original `train.csv` and `later.csv` are tracked by DVC but are not downloadable from GitHub: no DVC remote is configured.
- I must obtain the original group ZIP privately and place those CSVs in `data/raw/`.
- `holdout_features.csv` is already committed in `data/raw/`.
- Cleaning is implemented in `src/fare_data/cleaning.py` and `prepare.py`.
- Run: `python -m src.fare_data.prepare`
- Cleaned datasets are generated in `data/processed/`.
- Training Station Area `wait_min` was recorded in seconds and is divided by 60 during cleaning. Later and holdout already use minutes: do not divide them again.
- `luggage_bags = -1` becomes missing; preprocessing handles imputation.
- Receipt leakage is excluded, and booking spellings are normalized.
- `FEATURES` and `TARGET` are defined in `src/fare_data/cleaning.py`.
- Model construction is in `src/fare_model/pipeline.py`.
- V1 training is in `src/fare_model/train.py`.
- V1 is already fitted on all 1,000 cleaned training rows.
- Five settings were compared; Ridge alpha=10 won, with validation MAE about ₹11.1533.
- MLflow database: `mlflow.db`.
- Registered model name: `G035_MP196_fare`.
- Existing registry version: 1.
- Existing champion alias: version 1.
- Exported full preprocessing/model pipeline: `models/model.joblib`.
- Metadata: `models/model_metadata.json` and `reports/training_summary.json`.
- MLflow artifact directories are not committed. Database artifact paths may refer to another computer. Load `models/model.joblib` for the existing v1; do not assume `models:/` registry downloads work on my computer.
- Do not rerun the initial v1 training command: it deliberately refuses another initial registration.
- FastAPI, tests, Dockerfile, JSON logging, GitHub Actions and Kubernetes files are already implemented.
- Last verified CI passed 19 tests on Python 3.12 and 3.13.
- Monitoring fields in `reports/findings.yaml` remain null.
- No holdout predictions file exists yet.

## Remaining tasks

### 1. Monitoring
Compute PSI between cleaned `train.csv` and `later.csv` using 10 bins.

Report all numeric columns as the problem requires; populate the six feature entries already present in `findings.yaml`:

- `distance_km`
- `wait_min`
- `passengers`
- `hour`
- `luggage_bags`
- `fuel_price_rs`

Explain the binning convention, treatment of duplicate edges, missing values, zero-count bins and later values outside the training range. Use the course P13 convention if I can supply it; otherwise document the chosen convention and keep the code reproducible.

Identify the most drifted numeric predictor.

### 2. Group performance
Use existing v1 to calculate MAE on all `later.csv` separately for:

- Station Area
- Market
- Outskirts

Identify the worst-served zone.

### 3. Retraining
Sort `later.csv` by date using a deterministic tie order.

Use the first 70% (210 rows) for retraining.

Reserve the last 30% (90 rows) for comparison only.

Fit v2 on cleaned original train plus those first 210 later rows.

Reuse the selected v1 model configuration unless the problem requires otherwise.

Fit preprocessing within the pipeline on retraining data only.

Do not tune on the last 90 rows or train on them.

### 4. Evaluation and promotion
Evaluate v1 and v2 on the same final 90 rows.

Compute relative MAE improvement.

Promote v2 only if:

`MAE_v2 <= 0.92 * MAE_v1`

Handle zero baseline MAE explicitly rather than dividing by zero.

Record the decision exactly as `promote` or `keep`.

Register v2 as version 2 in the existing MLflow registry, even if it is not promoted.

Preserve version 1 and the existing history.

Set champion to version 2 only if the rule passes; otherwise keep version 1.

Log original train SHA-256 as `data_sha256`, useful parameters and actual MAE metrics.

Prevent accidental reruns from silently creating version 3 or overwriting the original v1.

Keep a reproducible v1 artifact before replacing `models/model.joblib`.

Ensure the exported model, champion alias, metadata and findings agree.

Document how v2 artifacts are loaded and exported on my computer.

### 5. Holdout predictions
Use the final champion to predict every row of `data/raw/holdout_features.csv`, with the appropriate cleaning already applied.

Write `predictions/holdout_predictions.csv`.

Exactly two columns:

- `record_id`
- `prediction`

Exactly 250 rows, preserving holdout order and IDs.

Check predictions are finite and there are no missing, extra or duplicated IDs.

Do not invent a holdout MAE: true holdout targets are unavailable.

### 6. Reports and tests
Fill every monitoring field in `reports/findings.yaml` using actual measured results.

Preserve every existing key and all completed data findings.

Keep `best_run_id` referring to the original v1 run.

Update `champion_version` accurately.

Save monitoring/retraining code under `src/`, read settings with `yaml.safe_load`, and append exact dependency pins only if necessary.

Add meaningful synthetic-data tests for PSI, the date-ordered split and the 8% promotion rule. CI must not require original CSVs.

Update README with reproducible commands and measured results.

Run all tests and verify the API still loads the final champion.

### 7. GitHub
First check local Git status, pull safely and create my own feature branch.

Do not overwrite teammates’ uncommitted changes or force-push.

Help me commit only relevant project files under my own identity, push my branch and open a pull request.

The required final artifacts include updated `mlflow.db`, `models/model.joblib`, model metadata, `reports/findings.yaml` and holdout predictions.

Exclude original train/later CSVs, virtual environments, caches, unrelated output files and credentials.

After merging, verify GitHub Actions is green for the final commit.

## Start here

First ask me:

1. Which operating system am I using?
2. Have I cloned the repository and received the original group ZIP?

Then give me only the first setup/check commands and wait for my output.

If an attachment or existing file is missing, ask for its contents rather than guessing its interface.

He should use his own GitHub account, understand the work he implements, and submit an honest individual contribution statement.
