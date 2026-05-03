import argparse
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.data.load_data import load_data
from src.data.clean_data import clean_data
from src.features.build_features import build_features
from src.models.churn_model import ChurnModel

def main():
    parser = argparse.ArgumentParser(description="Train Churn Prediction Model")
    parser.add_argument('--data', type=str, default=str(config.RAW_DATA_PATH), help='Path to raw dataset')
    parser.add_argument('--output', type=str, default=str(config.MODEL_PATH), help='Path to save the model')
    args = parser.parse_args()

    # 1. Load Data
    print("Loading data...")
    df_raw = load_data(args.data)

    # 2. Clean Data
    print("Cleaning data...")
    df_clean = clean_data(df_raw)

    # 3. Train/Test Split BEFORE feature engineering
    print("Splitting data...")
    X_raw = df_clean.drop(columns=[config.TARGET_COL])
    y_raw = df_clean[config.TARGET_COL]
    
    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_raw, y_raw, test_size=config.TEST_SIZE, random_state=config.RANDOM_SEED, stratify=y_raw
    )
    
    # Recombine for feature engineering (which expects the target col if is_training=True)
    df_train = X_train_raw.copy()
    df_train[config.TARGET_COL] = y_train_raw
    
    df_test = X_test_raw.copy()
    df_test[config.TARGET_COL] = y_test_raw

    # 4. Feature Engineering
    print("Engineering features...")
    X_train, y_train = build_features(df_train, is_training=True)
    X_test, y_test = build_features(df_test, is_training=False)

    # Save test set for evaluation script
    test_path = config.DATA_DIR / "processed" / "test.csv"
    df_test_saved = X_test.copy()
    df_test_saved[config.TARGET_COL] = y_test
    df_test_saved.to_csv(test_path, index=False)
    print(f"Test data saved to {test_path}")

    # 5. Model Training
    print("Training model...")
    # Best model based on README expectations
    model = ChurnModel(model_type='xgboost')
    model.train(X_train, y_train)

    # 6. Save Model
    model.save(Path(args.output))

if __name__ == "__main__":
    main()
