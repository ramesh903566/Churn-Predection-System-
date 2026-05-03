import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
import config
from src.data.load_data import load_data

def clean_data(df):
    """
    Cleans the raw churn DataFrame.
    """
    df_clean = df.copy()

    # 1. Drop customerID
    if config.ID_COL in df_clean.columns:
        df_clean.drop(columns=[config.ID_COL], inplace=True)

    # 2. Fix TotalCharges (string -> float)
    # Some rows have whitespace instead of empty values for TotalCharges
    if 'TotalCharges' in df_clean.columns:
        df_clean['TotalCharges'] = df_clean['TotalCharges'].replace(" ", np.nan)
        df_clean['TotalCharges'] = pd.to_numeric(df_clean['TotalCharges'])
        
        # Handle missing values in TotalCharges (impute with median)
        median_charges = df_clean['TotalCharges'].median()
        df_clean['TotalCharges'] = df_clean['TotalCharges'].fillna(median_charges)

    # 3. Encode Churn (Yes/No -> 1/0)
    if config.TARGET_COL in df_clean.columns:
        df_clean[config.TARGET_COL] = df_clean[config.TARGET_COL].map({'Yes': 1, 'No': 0})

    print(f"Data cleaning complete. Cleaned shape: {df_clean.shape}")
    
    # Check for any remaining NaNs
    if df_clean.isnull().sum().any():
        print("Warning: There are still missing values in the dataframe after cleaning.")
        print(df_clean.isnull().sum()[df_clean.isnull().sum() > 0])
        
    return df_clean

if __name__ == "__main__":
    df_raw = load_data()
    df_cleaned = clean_data(df_raw)
    
    # Save the cleaned data
    config.PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_cleaned.to_csv(config.PROCESSED_DATA_PATH, index=False)
    print(f"Cleaned data saved to {config.PROCESSED_DATA_PATH}")
