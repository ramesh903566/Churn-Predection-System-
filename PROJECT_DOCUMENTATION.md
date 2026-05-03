# Customer Churn Prediction System - Detailed Documentation

## Project Overview
The Customer Churn Prediction System is an end-to-end machine learning solution designed to predict the likelihood of customers churning (leaving a service or canceling a subscription). Identifying at-risk customers early allows businesses to take proactive measures to retain them, significantly reducing revenue loss and improving customer satisfaction.

This system covers the entire machine learning lifecycle: data ingestion, preprocessing, model training, evaluation, and finally, deployment as a REST API using FastAPI.

## Architecture & Workflow

The project follows a standard modular ML workflow, organized into 5 primary phases:

1.  **Data Ingestion & Preprocessing:** Loading raw data, handling missing values, encoding categorical variables, scaling numerical features, and splitting data into training/testing sets. We also address class imbalance using techniques like SMOTE.
2.  **Feature Engineering:** Creating new predictive features from raw data to improve model performance.
3.  **Model Training:** Training an XGBoost classifier, which is highly effective for tabular data and handles class imbalances well.
4.  **Model Evaluation:** Assessing the model using metrics like Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
5.  **Deployment (Serving):** Deploying the trained model via a FastAPI web server to provide real-time predictions via HTTP endpoints.

## Tools and Technologies Used

### Core Languages & Frameworks
*   **Python (3.10+):** The primary programming language used for all data manipulation, model building, and API development.
*   **FastAPI:** A modern, high-performance web framework for building APIs with Python. It provides automatic interactive API documentation (Swagger UI).
*   **Uvicorn:** An ASGI web server implementation for Python, used to run the FastAPI application.

### Machine Learning & Data Science Libraries
*   **Pandas:** Used for data manipulation, cleaning, and analysis. It provides the DataFrame structure which is central to our data pipeline.
*   **NumPy:** Used for numerical operations and array manipulations.
*   **Scikit-Learn (sklearn):** Used for data preprocessing (scaling, encoding), data splitting (train_test_split), pipeline creation, and model evaluation metrics.
*   **XGBoost:** The core machine learning algorithm used. Gradient boosted decision trees provide excellent performance on structured tabular data.
*   **Imbalanced-Learn (imblearn):** Used to handle class imbalance in the target variable (churn). Techniques like SMOTE (Synthetic Minority Over-sampling Technique) generate synthetic samples for the minority class.
*   **Joblib:** Used for serializing (saving) and deserializing (loading) the trained machine learning models and preprocessing pipelines to/from disk.
*   **SHAP (SHapley Additive exPlanations):** Used for model interpretability, helping to understand which features most strongly influence the predictions.

### Visualization Libraries
*   **Matplotlib & Seaborn:** Used for exploratory data analysis (EDA) and visualizing model evaluation metrics (like Confusion Matrix and ROC curves).

### Infrastructure & Operations
*   **Docker:** Used to containerize the application, ensuring it runs consistently across different environments (development, testing, production).
*   **Make:** A build automation tool. The `Makefile` defines common commands (like `make run`, `make test`, `make build`) to simplify development workflows.
*   **Pytest:** The testing framework used to write and execute unit and integration tests for the ML pipeline and API endpoints.

## Project Structure Explained

*   `data/`: Contains raw and processed datasets.
*   `models/`: Stores the serialized (joblib) machine learning models and preprocessing pipelines.
*   `src/`: The core source code directory.
    *   `data/`: Scripts for data extraction, loading, and cleaning.
    *   `features/`: Scripts for feature engineering and transformation.
    *   `models/`: Scripts for defining, training, and evaluating models.
*   `app.py`: The main entry point for the FastAPI application. It defines the API routes (e.g., `/predict`).
*   `config.py`: Configuration settings and environment variable management.
*   `requirements.txt`: A list of all Python package dependencies required to run the project.
*   `Dockerfile`: Instructions for building the Docker container image.
*   `Makefile`: Shortcuts for common commands (e.g., running the app, running tests, building docker image).

## How We Built It (Step-by-Step)

1.  **Environment Setup:** We initialized a virtual environment and installed all required dependencies listed in `requirements.txt`.
2.  **Data Pipeline Creation:** We developed modular scripts in the `src/` directory to handle data loading, cleaning, and feature engineering.
3.  **Model Training Script:** We created a script to train the XGBoost model, evaluate its performance on a test set, and save the final model artifacts to the `models/` directory using `joblib`.
4.  **FastAPI Development:** We created `app.py` to define a `/predict` endpoint. This endpoint accepts customer data via a POST request (validated using Pydantic schemas), passes it through the loaded preprocessing pipeline, and feeds it into the XGBoost model to generate a churn prediction.
5.  **Containerization:** We wrote a `Dockerfile` that packages the application, its dependencies, and the trained model into a standalone image. This allows the API to be run easily using `docker run`.
6.  **Automation:** We added a `Makefile` to streamline repetitive commands.

## How to Run the System

### Locally (Without Docker)
1.  Activate the virtual environment: `source venv/bin/activate`
2.  Install requirements (if not already done): `pip install -r requirements.txt`
3.  Start the FastAPI server: `uvicorn app:app --reload`
4.  Access the API documentation at `http://127.0.0.1:8000/docs`

### With Docker
1.  Build the image: `docker build -t churn-prediction-api .`
2.  Run the container: `docker run -p 8000:8000 churn-prediction-api`
3.  Access the API documentation at `http://127.0.0.1:8000/docs`
