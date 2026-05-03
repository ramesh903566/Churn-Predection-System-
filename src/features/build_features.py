import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
import config

def build_features(df, is_training=True):
    """
    Applies feature engineering:
    - Adds ChargesPerMonth
    - One-hot encodes categorical variables
    - Scales numeric columns
    - Applies SMOTE (only if training)
    """
    df_feat = df.copy()

    # 1. New Feature: ChargesPerMonth
    # Add a small epsilon to avoid division by zero
    df_feat['ChargesPerMonth'] = df_feat['TotalCharges'] / (df_feat['tenure'] + 1e-5)

    # Separate target
    y = None
    if config.TARGET_COL in df_feat.columns:
        y = df_feat[config.TARGET_COL]
        X = df_feat.drop(columns=[config.TARGET_COL])
    else:
        X = df_feat

    # 2. One-hot encoding
    # We use get_dummies, but in a real prod system, consider sklearn's OneHotEncoder for strict column matching
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    X = pd.get_dummies(X, columns=categorical_cols, drop_first=False)

    # Ensure boolean columns are numeric (for XGBoost / Sklearn compatibility)
    X = X.astype(float)

    # 3. Scaling
    numeric_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 'ChargesPerMonth']
    scaler_path = config.MODEL_DIR / "scaler.pkl"
    
    if is_training:
        scaler = StandardScaler()
        X[numeric_cols] = scaler.fit_transform(X[numeric_cols])
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, scaler_path)
    else:
        if scaler_path.exists():
            scaler = joblib.load(scaler_path)
            X[numeric_cols] = scaler.transform(X[numeric_cols])
        else:
            print("Warning: Scaler not found during inference! Predictions may be inaccurate.")

    # 4. Handle class imbalance (SMOTE) - ONLY during training!
    if is_training and y is not None:
        # Check imbalance ratio
        class_counts = y.value_counts()
        imbalance_ratio = class_counts.max() / class_counts.min()
        
        if imbalance_ratio > 3.0:
            print(f"Imbalance ratio {imbalance_ratio:.2f} > 3:1. Applying SMOTE.")
            smote = SMOTE(random_state=config.RANDOM_SEED)
            X, y = smote.fit_resample(X, y)
        else:
            print(f"Imbalance ratio {imbalance_ratio:.2f} <= 3:1. No SMOTE needed.")

    if y is not None:
        return X, y
    return X
