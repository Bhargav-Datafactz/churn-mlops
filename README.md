# 🔄 Telecom Customer Churn Prediction — MLOps Pipeline

End-to-end MLOps pipeline for predicting customer churn using machine learning, with automated training, versioning, containerization, orchestration, and CI/CD.

## 📋 Project Overview

| Component | Technology |
|-----------|-----------|
| ML Model | RandomForest (scikit-learn) |
| Data Versioning | DVC |
| Experiment Tracking | MLflow (SQLite backend) |
| Model Registry | MLflow Model Registry |
| API Serving | FastAPI + Uvicorn |
| Containerization | Docker |
| Orchestration | Kubernetes (minikube) |
| ML Serving | KServe InferenceService |
| CI/CD | GitHub Actions |
| Infrastructure | Azure VM (Ubuntu 24.04) |

## 🏗️ Architecture
```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Git Push    │────▶│  GitHub      │────▶│  CI/CD       │
│  (Code/Data) │     │  Actions     │     │  Pipeline    │
└─────────────┘     └─────────────┘     └──────┬──────┘
                                                │
                    ┌───────────────────────────┤
                    ▼                           ▼
             ┌─────────────┐           ┌─────────────┐
             │  DVC Repro   │           │  Docker      │
             │  (Pipeline)  │           │  Build       │
             └──────┬──────┘           └──────┬──────┘
                    │                          │
        ┌───────────┼───────────┐              ▼
        ▼           ▼           ▼       ┌─────────────┐
┌──────────┐ ┌──────────┐ ┌─────────┐  │  Kubernetes  │
│Preprocess│ │  Train   │ │Evaluate │  │  / KServe    │
│          │ │  +MLflow │ │+Metrics │  │  Deployment  │
└──────────┘ └──────────┘ └─────────┘  └─────────────┘
```

## 📊 Dataset

Synthetic telecom customer dataset with 5,000 records and 12 features:

| Feature | Description |
|---------|------------|
| tenure | Months as customer (1-72) |
| monthly_charges | Monthly bill amount ($18-$118) |
| total_charges | Total amount charged |
| contract | Month-to-month, One year, Two year |
| payment_method | Electronic check, Mailed check, Bank transfer, Credit card |
| internet_service | DSL, Fiber optic, No |
| online_security | Yes, No, No internet |
| tech_support | Yes, No, No internet |
| gender | Male, Female |
| senior_citizen | 0 or 1 |
| partner | Yes, No |
| dependents | Yes, No |
| **churn** | **Target: 0 (Stay) or 1 (Leave)** |

## 🚀 Quick Start

### Prerequisites
- Python 3.12+
- Docker
- Git

### Setup
```bash
git clone https://github.com/Bhargav-Datafactz/churn-mlops.git
cd churn-mlops
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run Pipeline
```bash
python3 src/generate_data.py    # Generate dataset
dvc repro                       # Run full pipeline
```

### Run API Server
```bash
python3 src/serve.py
# API: http://localhost:8000
# Docs: http://localhost:8000/docs
```

### Run with Docker
```bash
docker build -t churn-api:v1 .
docker run -d -p 8000:8000 churn-api:v1
```

### Test Prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 5,
    "monthly_charges": 89.5,
    "total_charges": 450.0,
    "contract": 0,
    "payment_method": 0,
    "internet_service": 1,
    "online_security": 1,
    "tech_support": 1,
    "gender": 0,
    "senior_citizen": 0,
    "partner": 1,
    "dependents": 0
  }'
```

Response:
```json
{
  "churn": 1,
  "churn_probability": 0.8089,
  "risk_level": "High"
}
```

## 🔧 MLOps Components

### 1. DVC Pipeline (`dvc.yaml`)
Three-stage pipeline: preprocess → train → evaluate
- Smart caching: only re-runs changed stages
- Parameter tracking via `params.yaml`

### 2. MLflow Tracking
- SQLite backend (`sqlite:///mlflow.db`)
- Logs: parameters, metrics, artifacts, models
- Model Registry with alias-based promotion (@production)

### 3. Docker
- Multi-layer Dockerfile with layer caching
- `.dockerignore` for lean images
- FastAPI server serves predictions on port 8000

### 4. Kubernetes
- `k8s-deployment.yaml`: 3-replica deployment with resource limits
- Service with NodePort for external access
- Rolling updates and self-healing

### 5. KServe
- `kserve-inferenceservice.yaml`: sklearn model serving
- V2 inference protocol
- Scale-to-zero capability

### 6. CI/CD (GitHub Actions)
- Triggers on push to main (src/**, params.yaml, requirements.txt)
- Pipeline: Install → Generate Data → Train → Validate → Build Docker
- Accuracy gate: blocks deployment if ROC-AUC < 0.65
- Manual trigger via workflow_dispatch

## 📈 Model Metrics

| Metric | Value |
|--------|-------|
| Accuracy | 0.653 |
| F1 Score | 0.491 |
| Precision | 0.539 |
| Recall | 0.450 |
| ROC-AUC | 0.689 |

## 📁 Project Structure
```
churn-mlops/
├── .github/workflows/
│   └── ml-pipeline.yaml        # CI/CD workflow
├── data/
│   ├── churn.csv               # Raw dataset (DVC tracked)
│   └── prepared/               # Train/test splits
├── src/
│   ├── generate_data.py        # Dataset generation
│   ├── preprocess.py           # Feature encoding + split
│   ├── train.py                # Model training + MLflow
│   ├── evaluate.py             # Metrics + MLflow logging
│   └── serve.py                # FastAPI prediction server
├── models/
│   └── model.pkl               # Trained model
├── metrics/
│   ├── metrics.json            # Performance metrics
│   └── confusion.csv           # Confusion matrix
├── Dockerfile                  # Container definition
├── docker-compose.yaml         # Multi-service setup
├── k8s-deployment.yaml         # Kubernetes manifests
├── kserve-inferenceservice.yaml # KServe config
├── dvc.yaml                    # DVC pipeline definition
├── params.yaml                 # Hyperparameters
└── requirements.txt            # Python dependencies
```

## 👤 Author

**Bhargav** — Datafactz
