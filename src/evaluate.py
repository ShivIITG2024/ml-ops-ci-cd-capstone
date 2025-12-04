import os
import json
import yaml
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

PARAMS_FILE = "params.yaml"
RAW_DATA_PATH = os.path.join("data", "raw", "breast_cancer.csv")
MODEL_PATH = os.path.join("models", "model.joblib")

def load_params():
    with open(PARAMS_FILE, "r") as f:
        return yaml.safe_load(f)

def evaluate():
    params = load_params()
    data_cfg = params["data"]
    train_cfg = params["training"]
    target_col = train_cfg["target_column"]

    df = pd.read_csv(RAW_DATA_PATH)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
        stratify=y,
    )

    model = joblib.load(MODEL_PATH)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    metrics = {
        "accuracy": acc,
        "f1_score": f1,
    }

    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Evaluation - Accuracy: {acc:.4f}, F1: {f1:.4f}")
    return metrics

if __name__ == "__main__":
    evaluate()

