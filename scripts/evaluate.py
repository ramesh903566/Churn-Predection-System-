import argparse
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.models.churn_model import ChurnModel

def plot_confusion_matrix(y_true, y_pred, output_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['No Churn (0)', 'Churn (1)'],
                yticklabels=['No Churn (0)', 'Churn (1)'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def plot_roc_curve(y_true, y_probs, output_path):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Evaluate Churn Prediction Model")
    parser.add_argument('--model', type=str, default=str(config.MODEL_PATH), help='Path to trained model')
    parser.add_argument('--data', type=str, default=str(config.DATA_DIR / "processed" / "test.csv"), help='Path to processed test data')
    args = parser.parse_args()

    # Load Model
    print(f"Loading model from {args.model}...")
    try:
        model = ChurnModel.load(Path(args.model))
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    # Load Test Data
    print(f"Loading test data from {args.data}...")
    try:
        df_test = pd.read_csv(args.data)
    except FileNotFoundError:
        print(f"Test data not found at {args.data}. Please run train.py first.")
        return

    y_test = df_test[config.TARGET_COL]
    X_test = df_test.drop(columns=[config.TARGET_COL])

    # Evaluate
    print("Evaluating model...")
    metrics = model.evaluate(X_test, y_test)
    
    print("\n--- Evaluation Metrics ---")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    
    # Generate Plots
    reports_dir = config.ROOT_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)
    
    print("\nGenerating plots...")
    y_preds = model.predict(X_test)
    y_probs = model.predict_proba(X_test)
    
    cm_path = reports_dir / "confusion_matrix.png"
    roc_path = reports_dir / "roc_curve.png"
    
    plot_confusion_matrix(y_test, y_preds, cm_path)
    plot_roc_curve(y_test, y_probs, roc_path)
    
    print(f"Plots saved to {reports_dir}")

if __name__ == "__main__":
    main()
