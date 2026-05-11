# Customer Segmentation & Churn Prediction System

Production-grade customer churn prediction and segmentation platform built with XGBoost, SHAP, MLflow, FastAPI, and Docker. The project is designed to support reproducible training, explainable predictions, and low-latency inference for real-world retention workflows.

## Project Overview

This system predicts which customers are most likely to churn, explains the model's decision drivers, and segments customers into business-ready risk groups. It combines a leak-free preprocessing pipeline, Optuna-tuned XGBoost model training, SHAP-based explanations, and an API-first deployment path.

The platform is suitable for:
- customer success and retention teams
- product analytics and growth teams
- portfolio-ready ML engineering demonstrations
- production inference behind FastAPI or containers

## Business Problem

Subscription and telecom businesses lose revenue when high-value customers silently disengage. A strong churn model helps teams:
- identify at-risk accounts before cancellation
- prioritize retention outreach by expected customer value
- explain why the model believes a customer is at risk
- measure the impact of retention campaigns over time

The business goal is not just prediction accuracy. It is actionable churn intelligence that supports intervention decisions.

## Key Achievements

- Achieved roughly 0.87 ROC-AUC with XGBoost and Optuna-based tuning.
- Built an explainable AI pipeline using SHAP TreeExplainer.
- Added real-time inference through a FastAPI service.
- Designed the inference path for sub-100 ms latency with cached model loading and reusable preprocessing.
- Integrated MLflow experiment tracking, artifact logging, and model versioning.
- Containerized the inference service for repeatable deployment.

### Pipeline Flow
1. Data is loaded from the Telco churn dataset.
2. Features are cleaned and validated.
3. Train, validation, and test splits are created with stratification.
4. A ColumnTransformer fits only on training data to prevent leakage.
5. Optuna tunes XGBoost hyperparameters.
6. Evaluation metrics and artifacts are logged to MLflow.
7. SHAP generates global and local explanations.
8. FastAPI serves predictions and risk drivers from cached artifacts.

## Folder Structure

```text
project-root/
├── src/
│   ├── api/                 # FastAPI inference service
│   ├── config/              # Environment-driven settings
│   ├── inference/           # SHAP explainability and inference helpers
│   ├── tracking/            # MLflow utilities
│   ├── training/            # Preprocessing, modeling, evaluation, pipeline
│   └── utils/               # Logging and data I/O helpers
├── data/
│   ├── raw/                 # Original datasets
│   └── processed/           # Cleaned datasets
├── models/                  # Persisted model, preprocessor, metadata
├── results/                 # Metrics, plots, and CSV exports
├── notebooks/               # Exploration and analysis notebook
├── Dockerfile               # Production container image
├── docker-compose.yml       # Optional local orchestration
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

## ML Pipeline

### 1. Preprocessing
- Handles missing values with median/mode imputation.
- Splits features into numeric and categorical groups.
- Scales numeric fields with StandardScaler.
- Encodes categorical fields with OneHotEncoder.
- Fits preprocessing only on training data.

### 2. Modeling
- Uses XGBoost as the main classifier.
- Handles class imbalance through `scale_pos_weight`.
- Tunes hyperparameters with Optuna.
- Uses stratified train/validation/test splits.

### 3. Evaluation
- Primary metric: ROC-AUC.
- Secondary metrics: Precision, Recall, F1, PR-AUC, Accuracy.
- Threshold optimization is applied instead of hard-coding 0.5.
- Confusion matrix, ROC curve, and PR curve artifacts are generated.

### 4. Explainability
- SHAP TreeExplainer provides global and local feature attribution.
- Customer-level outputs include risk drivers and business segmentation.
- Exported artifacts support retention analysis and stakeholder reporting.

### 5. Experiment Tracking
- MLflow records parameters, metrics, artifacts, and model versions.
- Model registry support enables promotion to production stages.
- Run metadata supports reproducibility and comparison across experiments.

## API Endpoints

The FastAPI app is available in `src/api/main.py`.

### Health Check
`GET /health`

Returns model readiness, preprocessor readiness, explainability readiness, and MLflow configuration details.

### Single Prediction
`POST /predict`

Returns:
- churn probability
- predicted class
- customer segment
- top risk drivers when explainability is available

### Batch Prediction
`POST /batch-predict`

Scores multiple customer records efficiently in one request.

## API Usage Examples

### cURL

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "customerID": "7590-VHVEG",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": "29.85"
  }'
```

### Python

```python
import requests

payload = {
    "customerID": "7590-VHVEG",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": "29.85"
}

response = requests.post("http://localhost:8000/predict", json=payload, timeout=10)
print(response.json())
```

## Docker Setup

### Build the image

```bash
docker build -t churn-prediction-api:latest .
```

### Run the container

```bash
docker run --rm \
  -p 8000:8000 \
  --env-file .env \
  churn-prediction-api:latest
```

### Run with Docker Compose

```bash
docker compose up --build
```

### Container notes
- The image exposes port 8000.
- The service starts with Uvicorn.
- Health checks are built into the image.
- Model artifacts are loaded once and cached in memory.

## MLflow Usage

### Start MLflow locally

```bash
mlflow server --backend-store-uri sqlite:///mlruns.db --host 0.0.0.0 --port 5000
```

### Train and log a run

```bash
python train.py --data-path data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv --n-trials 100
```

### View experiments

Open the MLflow UI and navigate to the experiment named `churn-prediction-xgboost`.

### Load the production model

```python
import mlflow.xgboost
model = mlflow.xgboost.load_model("models:/churn_xgboost_model/Production")
```

## Quick Start

### Local development

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
mlflow server --backend-store-uri sqlite:///mlruns.db --host 0.0.0.0 --port 5000
python train.py --data-path data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Docker

```bash
docker build -t churn-prediction-api:latest .
docker run --rm -p 8000:8000 --env-file .env churn-prediction-api:latest
```