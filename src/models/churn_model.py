import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
import config

class ChurnModel:
    def __init__(self, model_type='xgboost'):
        self.model_type = model_type
        self.model = None
        self.feature_names = None
        self.threshold = 0.5  # Default threshold
        
        if self.model_type == 'logistic':
            self.model = LogisticRegression(random_state=config.RANDOM_SEED, max_iter=1000)
        elif self.model_type == 'random_forest':
            self.model = RandomForestClassifier(random_state=config.RANDOM_SEED)
        elif self.model_type == 'xgboost':
            self.model = XGBClassifier(random_state=config.RANDOM_SEED, eval_metric='logloss')
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    def train(self, X_train, y_train):
        print(f"Training {self.model_type} model...")
        self.feature_names = list(X_train.columns)
        self.model.fit(X_train, y_train)
        
        # Tune threshold for better recall
        # In a real scenario, you'd use a validation set for this.
        # We'll use a heuristic threshold here.
        y_probs = self.model.predict_proba(X_train)[:, 1]
        best_thresh = 0.5
        best_recall = 0
        for thresh in np.arange(0.3, 0.7, 0.05):
            preds = (y_probs >= thresh).astype(int)
            rec = recall_score(y_train, preds)
            # Find a threshold that keeps recall high (e.g., > 0.8) while balancing precision
            if rec > best_recall:
                best_recall = rec
                best_thresh = thresh
        
        # Manually favoring recall based on business goals
        self.threshold = min(0.4, best_thresh) 
        print(f"Model trained. Chosen threshold for Recall optimization: {self.threshold:.2f}")

    def predict_proba(self, X):
        # Align columns
        if self.feature_names is not None:
            # Add missing columns with 0
            for col in self.feature_names:
                if col not in X.columns:
                    X[col] = 0
            # Drop extra columns
            X = X[self.feature_names]
            
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X):
        probs = self.predict_proba(X)
        return (probs >= self.threshold).astype(int)

    def evaluate(self, X_test, y_test):
        probs = self.predict_proba(X_test)
        preds = (probs >= self.threshold).astype(int)
        
        metrics = {
            'Accuracy': accuracy_score(y_test, preds),
            'Precision': precision_score(y_test, preds),
            'Recall': recall_score(y_test, preds),
            'F1': f1_score(y_test, preds),
            'ROC-AUC': roc_auc_score(y_test, probs)
        }
        return metrics

    def save(self, filepath=None):
        path = filepath if filepath else config.MODEL_PATH
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            'model': self.model,
            'feature_names': self.feature_names,
            'threshold': self.threshold
        }, path)
        print(f"Model saved to {path}")

    @classmethod
    def load(cls, filepath=None):
        path = filepath if filepath else config.MODEL_PATH
        data = joblib.load(path)
        
        # Infer model type from instance
        if isinstance(data['model'], XGBClassifier):
            instance = cls('xgboost')
        elif isinstance(data['model'], RandomForestClassifier):
            instance = cls('random_forest')
        else:
            instance = cls('logistic')
            
        instance.model = data['model']
        instance.feature_names = data['feature_names']
        instance.threshold = data.get('threshold', 0.5)
        print(f"Model loaded from {path}")
        return instance
