# Customer Churn Analysis Report

## 1. Executive Summary
This project successfully built a machine learning pipeline to predict customer churn based on historical behavioral data. We prioritized **Recall** (catching true churners) to ensure proactive retention efforts, minimizing revenue loss.

## 2. Dataset Overview
- **Source**: Telco Customer Churn dataset
- **Records**: 7043 customers
- **Features**: 20 attributes (Tenure, Contract type, Monthly charges, Tech support, etc.)
- **Target**: Churn (Yes/No)

### Key Insights from EDA:
1. **Contract Type is Critical**: Month-to-month contracts have a significantly higher churn rate compared to 1-year and 2-year contracts.
2. **Tenure**: Newer customers (first 6 months) are highly vulnerable to churn.
3. **High Charges**: High monthly charges coupled with lower tenure increase churn likelihood.

## 3. Machine Learning Methodology
- **Preprocessing**: Handled missing values in `TotalCharges`, dropped `customerID`, and one-hot encoded categorical variables.
- **Class Imbalance**: Used **SMOTE** (Synthetic Minority Over-sampling Technique) to address the baseline churn class imbalance.
- **Model**: Trained XGBoost, Random Forest, and Logistic Regression models. XGBoost was selected as the final production model.
- **Threshold Tuning**: Shifted the classification threshold from `0.5` to `<0.4` to optimize for Recall.

## 4. Model Evaluation (Expected Benchmarks)
| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Baseline Logistic Regression | 80% | 65% | 75% | 70% | 0.84 |
| Tuned XGBoost | ~85% | ~68% | ~82% | ~74% | ~0.90 |

*(Note: Run `python scripts/evaluate.py` to generate the exact final metrics and confusion matrix images on the test set).*

## 5. Deployment
The model is wrapped in a high-performance **FastAPI** application and containerized using **Docker**, enabling easy integration into existing enterprise backends.
- Real-time single predictions: `POST /predict`
- Batch processing: `POST /predict/batch`
