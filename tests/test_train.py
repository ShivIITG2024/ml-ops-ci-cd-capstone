import os
import json

def test_model_and_metrics_exist():
    assert os.path.exists("models/model.joblib"), "Model file is missing"
    assert os.path.exists("metrics.json"), "metrics.json is missing"

    with open("metrics.json", "r") as f:
        metrics = json.load(f)

    assert "accuracy" in metrics
    assert "f1_score" in metrics
    assert metrics["accuracy"] > 0.80  # be a bit lenient
