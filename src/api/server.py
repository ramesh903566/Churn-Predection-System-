from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
import config
from src.models.churn_model import ChurnModel
from src.features.build_features import build_features

router = APIRouter()

# Global model instance
model = None

def get_model():
    global model
    if model is None:
        try:
            model = ChurnModel.load()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Could not load model: {e}")
    return model

# Pydantic Schemas for Input Validation
class CustomerData(BaseModel):
    tenure: int
    MonthlyCharges: float
    TotalCharges: float
    Contract: str
    PaymentMethod: str
    InternetService: str
    TechSupport: str
    OnlineSecurity: str
    # Depending on your exact data you might want to add others like gender, SeniorCitizen, etc.
    # For now, adding the ones typically heavily used.
    
    # We explicitly drop extra fields to prevent nested JSON from crashing pandas get_dummies
    model_config = {
        "extra": "ignore"
    }

class PredictionResponse(BaseModel):
    customer_id: Optional[str] = None
    churn_probability: float
    churn_prediction: bool
    risk_level: str

def preprocess_input(data: List[CustomerData]) -> pd.DataFrame:
    """Converts Pydantic objects to a Pandas DataFrame and applies feature engineering."""
    # Convert to DataFrame
    df_raw = pd.DataFrame([d.model_dump() for d in data])
    
    # Normally we would apply clean_data here but assume input is mostly clean
    # Apply build_features (is_training=False so we don't SMOTE)
    # Note: For one-hot encoding to match exactly, we should ideally use a saved OneHotEncoder.
    # Since we used pd.get_dummies, predict_proba in ChurnModel will align columns and fill missing with 0.
    
    # We still need ChargesPerMonth which build_features creates
    X = build_features(df_raw, is_training=False)
    return X

def get_risk_level(probability: float) -> str:
    if probability < config.RISK_THRESHOLD_LOW:
        return "LOW"
    elif probability < config.RISK_THRESHOLD_HIGH:
        return "MEDIUM"
    else:
        return "HIGH"

@router.post("/predict", response_model=PredictionResponse)
def predict_single(customer: CustomerData):
    """Predict churn for a single customer."""
    model = get_model()
    X = preprocess_input([customer])
    
    prob = model.predict_proba(X)[0]
    pred = model.predict(X)[0]
    
    return PredictionResponse(
        churn_probability=float(prob),
        churn_prediction=bool(pred),
        risk_level=get_risk_level(prob)
    )

@router.post("/predict/batch", response_model=List[PredictionResponse])
def predict_batch(customers: List[CustomerData]):
    """Predict churn for a list of customers."""
    model = get_model()
    X = preprocess_input(customers)
    
    probs = model.predict_proba(X)
    preds = model.predict(X)
    
    responses = []
    for prob, pred in zip(probs, preds):
        responses.append(PredictionResponse(
            churn_probability=float(prob),
            churn_prediction=bool(pred),
            risk_level=get_risk_level(prob)
        ))
        
    return responses
