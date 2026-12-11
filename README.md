# 🛡️ FraudGuard 360 — AI-Powered Credit Card Fraud Detection

> Full-stack fraud detection platform with real-time monitoring, multi-model comparison, explainable AI, and anomaly detection.

## Features

- **6 ML Models**: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, Extra Trees, AdaBoost
- **Real-Time Stream**: Simulated live transaction feed with instant predictions (SSE)
- **Explainable AI**: SHAP / feature importance explanations for every prediction
- **Anomaly Detection**: Isolation Forest for discovering novel fraud patterns
- **Interactive Dashboard**: Dark-mode UI with Chart.js visualizations
- **Analytics Page**: Radar charts, confusion matrices, feature importance, prediction history
- **SQLite Storage**: All predictions stored with timestamps and model info

## Prerequisites

- Python 3.9+
- [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place dataset
#    Download creditcard.csv → data/creditcard.csv

# 3. Preprocess data (scale + SMOTE)
python -c "from backend.data_engineering.preprocessing import preprocess; preprocess(force=True)"

# 4. Train all 6 models
python -c "from backend.models.train_models import train_all; train_all()"

# 5. Launch
python app.py
```

Open **http://localhost:5000**

## Project Structure

```
mini project/
├── app.py                              # Flask API (main entry point)
├── requirements.txt
├── backend/
│   ├── data_engineering/
│   │   ├── preprocessing.py            # Load → scale → SMOTE → save
│   │   ├── feature_engine.py           # Feature scaling utilities
│   │   └── stream_simulator.py         # Real-time transaction simulator
│   ├── models/
│   │   ├── train_models.py             # Train 6 classifiers
│   │   ├── predict.py                  # Multi-model prediction engine
│   │   ├── explainer.py                # SHAP / feature importance
│   │   └── anomaly_detector.py         # Isolation Forest anomaly detection
│   └── utils/
│       ├── db.py                       # SQLite operations
│       └── metrics.py                  # Metric calculations
├── templates/
│   ├── dashboard.html                  # Main dashboard
│   └── analytics.html                  # Deep analytics page
├── static/css/style.css                # Design system
├── data/
│   ├── creditcard.csv                  # Raw dataset (you provide)
│   └── processed/                      # Generated arrays
├── models/                             # Scalers (from preprocessing)
├── ml_models/saved_models/             # Trained model .pkl files
├── Dockerfile
└── docker-compose.yml
```

## API Endpoints

| Method | Endpoint             | Description                              |
|--------|----------------------|------------------------------------------|
| GET    | `/`                  | Dashboard                                |
| GET    | `/analytics`         | Analytics page                           |
| GET    | `/health`            | Health check + model info                |
| POST   | `/predict`           | Predict with selected model              |
| POST   | `/predict/all`       | Predict with ALL models                  |
| POST   | `/explain`           | Feature-level explanation                |
| GET    | `/feature-importance`| Global feature importance                |
| GET    | `/models`            | List models + comparison metrics         |
| GET    | `/stream`            | SSE real-time transaction stream          |
| GET    | `/counts`            | Fraud / legit counters                   |
| GET    | `/stats`             | Aggregate statistics                     |
| GET    | `/history?n=30`      | Recent predictions                       |
| GET    | `/hourly`            | Hourly prediction counts                 |
| POST   | `/anomaly/detect`    | Anomaly score for a transaction          |

## Docker

```bash
# Place creditcard.csv in data/ first
docker-compose up --build
```

## Tech Stack

- **Backend**: Python 3.9, Flask, scikit-learn, imbalanced-learn, SHAP
- **Frontend**: Vanilla HTML/CSS/JS, Chart.js
- **Database**: SQLite
- **ML Models**: LR, DT, RF, GBT, ExtraTrees, AdaBoost, Isolation Forest
