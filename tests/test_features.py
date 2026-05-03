import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.features.build_features import build_features

@pytest.fixture
def sample_clean_data():
    return pd.DataFrame({
        'tenure': [10, 20, 30],
        'MonthlyCharges': [50.0, 60.0, 70.0],
        'TotalCharges': [500.0, 1200.0, 2100.0],
        'Contract': ['Month-to-month', 'One year', 'Two year'],
        'Churn': [1, 0, 0]
    })

def test_build_features_creates_charges_per_month(sample_clean_data):
    X, y = build_features(sample_clean_data, is_training=True)
    assert 'ChargesPerMonth' in X.columns
    # Check scaling roughly (values should be standardized)
    assert np.isclose(X['tenure'].mean(), 0, atol=1e-7)

def test_build_features_one_hot_encodes(sample_clean_data):
    X, y = build_features(sample_clean_data, is_training=True)
    assert 'Contract_One year' in X.columns or 'Contract_Two year' in X.columns
    assert 'Contract' not in X.columns

def test_build_features_predict_mode(sample_clean_data):
    # During prediction, we don't return y and don't apply SMOTE
    df_predict = sample_clean_data.drop(columns=['Churn'])
    X = build_features(df_predict, is_training=False)
    
    assert isinstance(X, pd.DataFrame)
    assert len(X) == 3 # No SMOTE rows added
