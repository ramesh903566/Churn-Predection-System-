# 🔁 Churn Prediction System

> A production-ready machine learning system that predicts customer churn using historical behavioral data — deployed as a real-time REST API.

---

## 📌 Problem Statement

In subscription-based industries (telecom, SaaS, digital services), customer churn silently erodes revenue before businesses can react. Traditional retention strategies are reactive — they engage customers *after* they've already decided to leave.

This project builds a **proactive, data-driven churn prediction engine** that:
- Analyzes historical customer data (tenure, usage, billing, contract type)
- Predicts churn probability per customer *before* it happens
- Exposes predictions via a REST API for real-time business integration
- Deploys to cloud (Render / Railway / Streamlit) for production use

---

## 🗂️ Project Structure

```
churn-prediction-system/
├── data/
│   ├── raw/                        # Original CSVs / JSON (never modified)
│   ├── processed/                  # Cleaned + feature-engineered data
│   └── external/                   # Third-party datasets, documentation
│
├── notebooks/
│   ├── data_exploration.ipynb      # EDA, distributions, correlation heatmaps
│   └── training_pipeline.ipynb     # End-to-end model training walkthrough
│
├── scripts/
│   ├── train.py                    # CLI: train model, save artifact
│   ├── evaluate.py                 # CLI: evaluate on test set, print metrics
│   └── predict.py                  # CLI: make single or batch predictions
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── load_data.py            # Read raw CSV/JSON into DataFrames
│   │   └── clean_data.py           # Null handling, type casting, encoding
│   ├── features/
│   │   └── build_features.py       # Feature engineering, scaling, selection
│   ├── models/
│   │   └── churn_model.py          # Model class: train, predict, save, load
│   ├── visualization/
│   │   └── plots.py                # EDA charts, confusion matrix, ROC curve
│   └── api/
│       └── server.py               # FastAPI route handlers (predict endpoint)
│
├── models/
│   └── churn_model.pkl             # Serialized trained model (joblib)
│
├── tests/
│   ├── test_data.py                # Unit tests for loading + cleaning
│   ├── test_features.py            # Unit tests for feature transforms
│   └── test_model.py               # Unit tests for model inference
│
├── reports/
│   └── churn_analysis_report.md    # Final analysis writeup + metrics summary
│
├── docs/
│   ├── design_document.md          # System architecture + design decisions
│   └── deployment.md               # Step-by-step deployment guide
│
├── .env.example                    # Template for environment variables
├── .gitignore
├── requirements.txt
├── setup.py
├── Dockerfile
├── Makefile
├── app.py                          # Main FastAPI entrypoint
├── config.py                       # Constants, paths, hyperparameters
└── README.md
```

---

## 🎯 Project Goals

| Goal | Details |
|------|---------|
| **Predict churn** | Binary classification: will this customer churn? (Yes / No + probability) |
| **Explainability** | Feature importance, SHAP values for model transparency |
| **Production API** | `/predict` endpoint accepting JSON, returning churn score |
| **Retrainable** | `make train` re-runs the full pipeline end-to-end |
| **Cloud deploy** | One-command deploy to Render / Railway |

---

## 🧱 System Architecture

```
Raw Data (CSV)
     │
     ▼
[ Data Loading ]  ──► src/data/load_data.py
     │
     ▼
[ Cleaning ]      ──► src/data/clean_data.py
     │
     ▼
[ Feature Eng. ]  ──► src/features/build_features.py
     │
     ▼
[ Model Train ]   ──► src/models/churn_model.py
     │
     ▼
[ Serialization ] ──► models/churn_model.pkl
     │
     ▼
[ FastAPI Server ] ──► src/api/server.py + app.py
     │
     ▼
[ Cloud Deploy ]  ──► Render / Railway / Streamlit
```

---

## 📊 Dataset

**Recommended:** [Telco Customer Churn — Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

### Key Features

| Feature | Type | Description |
|---------|------|-------------|
| `customerID` | ID | Unique identifier |
| `tenure` | Numeric | Months with company |
| `MonthlyCharges` | Numeric | Monthly bill amount |
| `TotalCharges` | Numeric | Cumulative charges |
| `Contract` | Categorical | Month-to-month / 1yr / 2yr |
| `PaymentMethod` | Categorical | Auto-pay, bank transfer, etc. |
| `InternetService` | Categorical | DSL, Fiber, None |
| `TechSupport` | Binary | Yes / No |
| `OnlineSecurity` | Binary | Yes / No |
| `Churn` | **Target** | Yes / No |

---

## 🔬 ML Pipeline

### Phase 1 — EDA (`notebooks/data_exploration.ipynb`)
- Class imbalance check (churn vs. non-churn ratio)
- Correlation heatmap
- Churn rate by contract type, tenure buckets, monthly charges
- Missing value analysis

### Phase 2 — Preprocessing (`src/data/clean_data.py`)
- Drop `customerID` (no predictive value)
- Convert `TotalCharges` from string → float (handle whitespace)
- Impute missing values (median for numeric, mode for categorical)
- Encode target: `Churn` → 0 / 1

### Phase 3 — Feature Engineering (`src/features/build_features.py`)
- One-hot encode categorical columns
- Standard scale numeric columns (`tenure`, `MonthlyCharges`, `TotalCharges`)
- Create interaction feature: `ChargesPerMonth = TotalCharges / tenure`
- Optionally apply SMOTE for class imbalance

### Phase 4 — Model Training (`src/models/churn_model.py`)
- **Baseline:** Logistic Regression
- **Primary:** Random Forest Classifier
- **Advanced:** XGBoost / LightGBM (optional)
- Hyperparameter tuning via `GridSearchCV` or `Optuna`
- Threshold tuning to optimize Recall (catching churners matters more than precision in most business contexts)

### Phase 5 — Evaluation (`scripts/evaluate.py`)

| Metric | Why It Matters |
|--------|---------------|
| Accuracy | Overall correctness |
| **Recall** | Don't miss actual churners |
| Precision | Don't waste retention budget |
| **F1-Score** | Balance of precision + recall |
| ROC-AUC | Ranking quality across thresholds |
| Confusion Matrix | Understand FP vs FN tradeoff |

---

## 🚀 API Reference

### Base URL
```
http://localhost:8000
```

### `POST /predict`

Predict churn for a single customer.

**Request Body:**
```json
{
  "tenure": 12,
  "MonthlyCharges": 65.5,
  "TotalCharges": 786.0,
  "Contract": "Month-to-month",
  "PaymentMethod": "Electronic check",
  "InternetService": "Fiber optic",
  "TechSupport": "No",
  "OnlineSecurity": "No"
}
```

**Response:**
```json
{
  "customer_id": null,
  "churn_probability": 0.82,
  "churn_prediction": true,
  "risk_level": "HIGH"
}
```

### `POST /predict/batch`

Predict churn for a list of customers (accepts array of above objects).

### `GET /health`

Returns `{ "status": "ok", "model_version": "1.0.0" }`.

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10+
- pip
- (Optional) Docker

### 1. Clone the repo
```bash
git clone https://github.com/your-username/churn-prediction-system.git
cd churn-prediction-system
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set environment variables
```bash
cp .env.example .env
# Edit .env with your settings
```

### 5. Add raw data
```bash
# Place your CSV inside:
data/raw/telco_churn.csv
```

---

## 🛠️ Usage

### Train the model
```bash
make train
# or
python scripts/train.py --data data/raw/telco_churn.csv --output models/churn_model.pkl
```

### Evaluate
```bash
make evaluate
# or
python scripts/evaluate.py --model models/churn_model.pkl --data data/processed/test.csv
```

### Single prediction (CLI)
```bash
python scripts/predict.py --input '{"tenure": 12, "MonthlyCharges": 65.5, ...}'
```

### Run API locally
```bash
make serve
# or
uvicorn app:app --reload --port 8000
```

### Run tests
```bash
make test
# or
pytest tests/ -v
```

### Docker
```bash
docker build -t churn-predictor .
docker run -p 8000:8000 churn-predictor
```

---

## ☁️ Deployment

### Option A — Render (Recommended for free tier)
1. Push to GitHub
2. Go to [render.com](https://render.com) → New Web Service
3. Connect your repo
4. Set **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
5. Set environment variables from `.env`
6. Deploy — Render gives you a live HTTPS URL

### Option B — Railway
1. Install CLI: `npm install -g @railway/cli`
2. `railway login && railway init`
3. `railway up`
4. Your API is live at a `*.railway.app` URL

### Option C — Streamlit (for interactive demo UI)
```bash
pip install streamlit
streamlit run streamlit_app.py
# Deploy free at streamlit.io/cloud
```

See [`docs/deployment.md`](docs/deployment.md) for full step-by-step guides.

---

## 📦 requirements.txt (Core Dependencies)

```
fastapi==0.111.0
uvicorn==0.30.1
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.5.0
xgboost==2.0.3
imbalanced-learn==0.12.3
joblib==1.4.2
matplotlib==3.9.0
seaborn==0.13.2
shap==0.45.1
python-dotenv==1.0.1
pydantic==2.7.4
pytest==8.2.2
```

---

## 🧪 Testing Strategy

| Test File | Covers |
|-----------|--------|
| `tests/test_data.py` | Raw loading, null counts, dtype correctness |
| `tests/test_features.py` | Encoding correctness, scaler fit/transform |
| `tests/test_model.py` | Prediction shape, probability range [0,1], serialization |

Run all: `pytest tests/ -v --tb=short`

---

## 📈 Expected Results

| Model | Accuracy | Recall | F1-Score | ROC-AUC |
|-------|----------|--------|----------|---------|
| Logistic Regression | ~80% | ~75% | ~72% | ~0.84 |
| Random Forest | ~82% | ~78% | ~76% | ~0.87 |
| XGBoost (tuned) | **~85%** | **~82%** | **~80%** | **~0.90** |

*Based on Telco Churn dataset benchmarks.*

---

## 📋 Makefile Commands

```makefile
make train      # Train model pipeline
make evaluate   # Evaluate on test set
make serve      # Start FastAPI server
make test       # Run pytest suite
make clean      # Remove __pycache__, .pyc files
make docker     # Build Docker image
make format     # Run black + isort
```

---

## 🗺️ Project Roadmap

### Phase 1 — Foundation (Week 1–2)
- [x] Project structure setup
- [ ] Dataset download + EDA notebook
- [ ] Data cleaning pipeline

### Phase 2 — Modeling (Week 3–4)
- [ ] Feature engineering module
- [ ] Baseline Logistic Regression
- [ ] XGBoost with tuning
- [ ] Evaluation metrics + plots

### Phase 3 — API (Week 5)
- [ ] FastAPI server + Pydantic schemas
- [ ] `/predict` and `/predict/batch` endpoints
- [ ] Input validation + error handling

### Phase 4 — Deployment (Week 6)
- [ ] Dockerfile
- [ ] Deploy to Render
- [ ] Health check + monitoring
- [ ] Streamlit demo UI (optional)

### Phase 5 — Polish (Week 7)
- [ ] Unit test suite (>80% coverage)
- [ ] GitHub Actions CI pipeline
- [ ] Final report + documentation

---

## 🤝 Contributing

1. Fork the repo
2. Create a branch: `git checkout -b feature/your-feature`
3. Commit with clear messages: `git commit -m "feat: add SHAP explainability"`
4. Push + open a Pull Request

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.

---

## 👤 Author

**Bunny**
- GitHub: [@your-username](https://github.com/your-username)
- LinkedIn: [your-profile](https://linkedin.com/in/your-profile)

---

> Built as part of a 20-month ML + Full-Stack Engineering roadmap.
> Stack: Python · FastAPI · Scikit-learn · XGBoost · Docker · Render
