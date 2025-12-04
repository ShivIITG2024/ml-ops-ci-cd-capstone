import os
import pandas as pd
from sklearn.datasets import load_breast_cancer

RAW_DATA_DIR = os.path.join("data", "raw")
RAW_DATA_PATH = os.path.join(RAW_DATA_DIR, "breast_cancer.csv")

def download_data():
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame  # includes features + 'target'

    # Rename columns to snake_case (no spaces) for easier API usage later
    rename_map = {
        "mean radius": "mean_radius",
        "mean texture": "mean_texture",
        "mean perimeter": "mean_perimeter",
        "mean area": "mean_area",
        "mean smoothness": "mean_smoothness",
        "mean compactness": "mean_compactness",
        "mean concavity": "mean_concavity",
        "mean concave points": "mean_concave_points",
        "mean symmetry": "mean_symmetry",
        "mean fractal dimension": "mean_fractal_dimension",
        "radius error": "radius_error",
        "texture error": "texture_error",
        "perimeter error": "perimeter_error",
        "area error": "area_error",
        "smoothness error": "smoothness_error",
        "compactness error": "compactness_error",
        "concavity error": "concavity_error",
        "concave points error": "concave_points_error",
        "symmetry error": "symmetry_error",
        "fractal dimension error": "fractal_dimension_error",
        "worst radius": "worst_radius",
        "worst texture": "worst_texture",
        "worst perimeter": "worst_perimeter",
        "worst area": "worst_area",
        "worst smoothness": "worst_smoothness",
        "worst compactness": "worst_compactness",
        "worst concavity": "worst_concavity",
        "worst concave points": "worst_concave_points",
        "worst symmetry": "worst_symmetry",
        "worst fractal dimension": "worst_fractal_dimension",
    }

    df = df.rename(columns=rename_map)

    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Saved breast cancer dataset to {RAW_DATA_PATH}")
    print("Columns:", df.columns.tolist())

if __name__ == "__main__":
    download_data()

