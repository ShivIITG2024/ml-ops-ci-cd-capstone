import os
import yaml
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

import mlflow
import mlflow.sklearn

PARAMS_FILE = "params.yaml"
RAW_DATA_PATH = os.path.join("data", "raw", "breast_cancer.csv")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model.joblib")

def load_params():
    with open(PARAMS_FILE, "r") as f:
        return yaml.safe_load(f)

def load_data():
    return pd.read_csv(RAW_DATA_PATH)

def train():
    params = load_params()
    data_cfg = params["data"]
    model_cfg = params["model"]
    train_cfg = params["training"]
    mlflow_cfg = params["mlflow"]

    target_col = train_cfg["target_column"]

    # MLflow setup
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    df = load_data()
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
        stratify=y,
    )

    os.makedirs(MODEL_DIR, exist_ok=True)

    with mlflow.start_run():
        mlflow.log_params({
            "test_size": data_cfg["test_size"],
            "random_state": data_cfg["random_state"],
            **model_cfg
        })

        model = RandomForestClassifier(
            n_estimators=model_cfg["n_estimators"],
            max_depth=model_cfg["max_depth"],
            n_jobs=model_cfg["n_jobs"],
            random_state=data_cfg["random_state"],
        )

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        joblib.dump(model, MODEL_PATH)
        mlflow.sklearn.log_model(model, artifact_path="model")

        print(f"Model trained. Accuracy: {acc:.4f}, F1: {f1:.4f}")
        print(f"Model saved to {MODEL_PATH}")

if __name__ == "__main__":
    train()

