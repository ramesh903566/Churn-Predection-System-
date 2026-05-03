import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.models.churn_model import ChurnModel

@pytest.fixture
def sample_training_data():
    X = pd.DataFrame({
        'tenure': np.random.rand(100),
        'MonthlyCharges': np.random.rand(100),
        'Contract_One year': np.random.randint(0, 2, 100)
    })
    y = pd.Series(np.random.randint(0, 2, 100))
    return X, y

def test_churn_model_training_and_prediction(sample_training_data):
    X, y = sample_training_data
    model = ChurnModel(model_type='logistic')
    model.train(X, y)
    
    # Test predictions
    preds = model.predict(X)
    probs = model.predict_proba(X)
    
    assert len(preds) == len(X)
    assert len(probs) == len(X)
    assert all(0 <= p <= 1 for p in probs)
    assert set(np.unique(preds)) <= {0, 1}

def test_model_save_and_load(sample_training_data, tmp_path):
    X, y = sample_training_data
    model = ChurnModel(model_type='logistic')
    model.train(X, y)
    
    save_path = tmp_path / "test_model.pkl"
    model.save(save_path)
    
    assert save_path.exists()
    
    loaded_model = ChurnModel.load(save_path)
    assert loaded_model.feature_names == list(X.columns)
    
    # Test that predictions match
    orig_preds = model.predict_proba(X)
    new_preds = loaded_model.predict_proba(X)
    np.testing.assert_array_almost_equal(orig_preds, new_preds)
