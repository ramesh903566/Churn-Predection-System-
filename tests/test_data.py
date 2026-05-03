import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.data.clean_data import clean_data

@pytest.fixture
def sample_raw_data():
    return pd.DataFrame({
        'customerID': ['1234-ABC', '5678-DEF'],
        'tenure': [12, 24],
        'MonthlyCharges': [50.0, 60.0],
        'TotalCharges': ['600.0', ' '],  # Intentional space for testing
        'Churn': ['Yes', 'No']
    })

def test_clean_data_drops_id(sample_raw_data):
    df_clean = clean_data(sample_raw_data)
    assert 'customerID' not in df_clean.columns

def test_clean_data_fixes_total_charges(sample_raw_data):
    df_clean = clean_data(sample_raw_data)
    assert pd.api.types.is_numeric_dtype(df_clean['TotalCharges'])
    # Second row was space, should be imputed with median (which is 600.0 here)
    assert df_clean['TotalCharges'].iloc[1] == 600.0

def test_clean_data_encodes_churn(sample_raw_data):
    df_clean = clean_data(sample_raw_data)
    assert set(df_clean['Churn'].unique()) <= {0, 1}
    assert df_clean['Churn'].iloc[0] == 1
    assert df_clean['Churn'].iloc[1] == 0
