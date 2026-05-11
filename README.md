# Customer Segmentation & Churn Prediction System

Production-grade customer churn prediction and segmentation platform built with XGBoost, SHAP, MLflow, FastAPI, and Docker. The project is designed to support reproducible training, explainable predictions, and low-latency inference for real-world retention workflows.

## Project Overview

This system predicts which customers are most likely to churn, explains the model's decision drivers, and segments customers into business-ready risk groups. It combines a leak-free preprocessing pipeline, Optuna-tuned XGBoost model training, SHAP-based explanations, and an API-first deployment path.

The platform is suitable for:
- customer success and retention teams
- product analytics and growth teams
- portfolio-ready ML engineering demonstrations
- production inference behind FastAPI or containers

### Pipeline Flow
1. Data is loaded from the Telco churn dataset.
2. Features are cleaned and validated.
3. Train, validation, and test splits are created with stratification.
4. A ColumnTransformer fits only on training data to prevent leakage.
5. Optuna tunes XGBoost hyperparameters.
6. Evaluation metrics and artifacts are logged to MLflow.
7. SHAP generates global and local explanations.
8. FastAPI serves predictions and risk drivers from cached artifacts.

## Evaluation Results

The XGBoost model achieved an accuracy of **77.14%** with a precision of **51.21%**, recall of **68.46%**, and an F1-score of **58.59%** on the test dataset. The model obtained a strong **ROC-AUC score of 0.8357** and a **PR-AUC score of 0.6334**, indicating good discrimination capability on imbalanced churn data.

Using an optimal classification threshold of **0.54**, the model achieved its best F1-score of **0.5981**.

From the confusion matrix:
- **720** customers were correctly classified as non-churners.
- **191** customers were correctly identified as churners.
- **182** non-churn customers were incorrectly predicted as churners.
- **88** churn customers were missed by the model.

SHAP analysis showed that the most important features influencing churn prediction were:
- Customer tenure
- Contract type
- Monthly charges
- Internet service type
- Online security and tech support services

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

## How to run this project
### Set up
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Run SHAP Analysis:
```bash
python explain.py --data-path data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv --model-path models/churn_model.pkl
```

### Start the API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```
Now visit http://127.0.0.1:8000/docs for interactive API documentation.

### API Endpoints
Health Check
`GET /health`

Single Prediction
`POST /predict`

Batch Prediction
`POST /batch-predict`

## API Usage Examples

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

## Docker Setup

### Build the image

```bash
docker build -t churn-prediction-api:latest .
```

### Run the container

```bash
docker run --rm -p 8000:8000 --env-file .env churn-prediction-api:latest
```

### Run with Docker Compose

```bash
docker compose up --build
```hon
import mlflow.xgboost
model = mlflow.xgboost.load_model("models:/churn_xgboost_model/Production")
```

```bash
docker build -t churn-prediction-api:latest .
```

### Run the container

```bash
docker run --rm \
  -p 800In another terminal0:8000 \
  --env-file .env \
  churn-prediction-api:latest
```

### Run with Docker Compose

```bash
do --bu
You can set 100 trials for quick start
```bash
python train.py --data-path data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv --n-trials 100
```ild
```