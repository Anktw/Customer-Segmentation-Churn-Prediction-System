# Customer Segmentation & Churn Prediction System

**Production-grade ML platform for customer churn prediction using XGBoost, Optuna, SHAP, and MLflow.**

**⚡ Quick Links:**
- 📖 [Complete Documentation](README_PRODUCTION.md) - Full project overview
- 🚀 [Quick Start Guide](QUICKSTART.md) - 5-minute setup with code examples
- 🔬 [MLflow Setup Guide](MLFLOW_SETUP.md) - Experiment tracking and model registry (650+ lines)
- 📋 [MLflow Commands](MLFLOW_COMMANDS.md) - CLI command reference
- 🏗️ [Implementation Guide](IMPLEMENTATION_GUIDE_MLFLOW.md) - What was built and how to use it
- 📐 [Architecture](AGENTS.md) - Enterprise ML standards and conventions

## 🎯 Key Features

✅ **XGBoost Classifier** - ROC-AUC ≥ 0.87 with Optuna hyperparameter optimization  
✅ **No Data Leakage** - ColumnTransformer preprocessing fit only on training data  
✅ **Class Imbalance Handling** - Automatic scale_pos_weight calculation  
✅ **SHAP Explainability** - Feature attribution and customer risk segmentation  
✅ **MLflow Tracking** - Complete experiment logging and model registry  
✅ **Production Ready** - Type hints, docstrings, structured logging, error handling

## 🚀 5-Minute Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start MLflow server (new terminal, keep running)
mlflow server --backend-store-uri sqlite:///mlruns.db

# 4. Run training (automatic MLflow logging)
python train.py \
  --data-path data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv \
  --target-column Churn \
  --n-trials 100

# 5. View dashboard
# Open http://127.0.0.1:5000 in browser

# 6. Run SHAP analysis
python explain.py \
  --data-path data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv \
  --model-path models/churn_model.pkl \
  --output-dir results/shap/
```

## 📊 What You Get

**After running training:**

```
✓ Trained XGBoost model (ROC-AUC ~0.88)
✓ MLflow experiment with all hyperparameters and metrics logged
✓ 6 evaluation metrics (ROC-AUC, F1, Precision, Recall, PR-AUC, Accuracy)
✓ 3 visualizations (Confusion Matrix, ROC Curve, PR Curve)
✓ Model registered to MLflow Model Registry

After running SHAP analysis:
✓ Feature importance plots
✓ Customer-level SHAP explanations
✓ Customer segmentation (High-Value At-Risk, Moderate Risk, Safe)
✓ CSV exports of results
```

## 📁 Project Structure

```
src/
├── config/settings.py              # Configuration management
├── utils/logger.py                 # Structured JSON logging
├── utils/data_io.py                # Data loading/saving
├── training/preprocessing.py       # ColumnTransformer (prevents leakage)
├── training/modeling.py            # XGBoost + Optuna optimization
├── training/evaluation.py          # Metrics and visualizations
├── training/pipeline.py            # Complete orchestration with MLflow
├── inference/explainer.py          # SHAP explainability service
└── tracking/mlflow_utils.py        # MLflow utilities

notebooks/
└── Customer_Segmentation_and_Retention.ipynb  # EDA and exploration

data/
├── raw/                            # Original datasets
└── processed/                      # Cleaned datasets

models/                             # Saved artifacts
├── churn_model.pkl
├── preprocessor.pkl
└── metadata.json

results/                            # Outputs and reports
├── evaluation metrics
├── high_value_at_risk_customers.csv
├── segment_profiles.csv
└── shap/                          # SHAP visualizations
```

## 📚 Documentation

| Document | Purpose |
|----------|---------|
| [README_PRODUCTION.md](README_PRODUCTION.md) | **START HERE** - Complete project overview with examples |
| [MLFLOW_SETUP.md](MLFLOW_SETUP.md) | MLflow setup, configuration, troubleshooting (650+ lines) |
| [MLFLOW_COMMANDS.md](MLFLOW_COMMANDS.md) | MLflow CLI commands quick reference |
| [IMPLEMENTATION_GUIDE_MLFLOW.md](IMPLEMENTATION_GUIDE_MLFLOW.md) | What was implemented and how to use it |
| [QUICKSTART.md](QUICKSTART.md) | Code examples and 5-minute setup |
| [AGENTS.md](AGENTS.md) | Enterprise ML standards and project conventions |
| [TRAINING_REFACTORING.md](TRAINING_REFACTORING.md) | Architecture decisions and design rationale |

## 🔧 Configuration

Create `.env` file from `.env.example`:

```bash
cp .env.example .env
```

Key settings:
```env
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_BACKEND_STORE_URI=sqlite:///mlruns.db
DATA_DIR=data/
MODEL_DIR=models/
RESULTS_DIR=results/
```

## 🏋️ Model Details

**XGBoost with Optuna Optimization:**
- 100 hyperparameter trials (configurable via CLI)
- Stratified 5-fold cross-validation
- Targets ROC-AUC ≥ 0.87
- Automatic class imbalance handling (scale_pos_weight)

**Preprocessing:**
- StandardScaler for numeric features
- OneHotEncoder for categorical features
- ColumnTransformer ensures no data leakage

**Evaluation:**
- 6 metrics: ROC-AUC, F1, Precision, Recall, PR-AUC, Accuracy
- Optimal threshold finding (not fixed at 0.5)
- Confusion matrix, ROC, and PR curve visualizations

## 🧠 Explainability

**SHAP TreeExplainer** provides:
- Global feature importance (across all customers)
- Local explanations (per-customer contributions)
- Feature dependence plots
- Customer risk segmentation:
  - **High-Value At-Risk:** High churn risk + high customer value → Priority for retention
  - **Moderate Risk:** Medium churn risk → Monitor and engage
  - **Safe:** Low churn risk → Maintain relationship

## 📊 MLflow Integration

**Automatic Experiment Tracking:**
- All hyperparameters logged
- All evaluation metrics logged
- Model artifacts stored (model.pkl, preprocessor.pkl)
- Visualizations logged (PNG files)
- Model automatically registered to Model Registry
- Support for version control and stage transitions (Development → Production)

**View Dashboard:**
```bash
# Server automatically running at:
http://127.0.0.1:5000

# Navigate:
Experiments → churn-prediction-xgboost → [Your Run]
```

**Load Production Model:**
```python
import mlflow.xgboost

model = mlflow.xgboost.load_model("models:/churn-model/Production")
predictions = model.predict_proba(X_new)[:, 1]
```

## ✅ Key Achievements

### Phase 1: Architecture & Standards ✅
- AGENTS.md with enterprise ML conventions

### Phase 2: XGBoost Training ✅
- Complete modular training pipeline
- No data leakage via ColumnTransformer
- Optuna hyperparameter optimization
- Comprehensive evaluation metrics

### Phase 3: SHAP Explainability ✅
- TreeExplainer integration
- Feature importance and customer segmentation
- CSV artifact exports

### Phase 4: MLflow Integration ✅
- Experiment tracking and logging
- Model registry with versioning
- Comprehensive setup documentation

## 🚀 Next Phases

- Phase 5: FastAPI inference server (REST API)
- Phase 6: Docker containerization
- Phase 7: Comprehensive unit tests
- Phase 8: Production monitoring and drift detection
