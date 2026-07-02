
"""
Iris Flower Classifier
========================


Requirements:
    pip install scikit-learn pandas numpy matplotlib --break-system-packages

Usage:
    python iris_classifier.py
"""

import pandas as pd
import numpy as np
import pickle

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)


# ---------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------
def load_data():
    """Loads the classic Iris dataset (built into scikit-learn, no download needed)."""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = iris.target
    df["species_name"] = df["species"].map(dict(enumerate(iris.target_names)))
    return df, iris.target_names


# ---------------------------------------------------------------------
# 2. TRAINING PIPELINE
# ---------------------------------------------------------------------
def train_model(df):
    feature_cols = ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]
    X = df[feature_cols]
    y = df["species"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale features (helps some models, and is good general practice)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Random Forest: strong, reliable default for small tabular datasets like this
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    print("=== Model Performance ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}\n")
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["setosa", "versicolor", "virginica"]))

    # Feature importance (which measurements matter most)
    print("Feature Importance:")
    for feat, imp in sorted(zip(feature_cols, model.feature_importances_), key=lambda x: -x[1]):
        print(f"  {feat:25s}: {imp:.3f}")

    return model, scaler, feature_cols


# ---------------------------------------------------------------------
# 3. PREDICTION HELPER
# ---------------------------------------------------------------------
def predict_flower(model, scaler, target_names, sepal_length, sepal_width, petal_length, petal_width):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    features_scaled = scaler.transform(features)
    pred = model.predict(features_scaled)[0]
    probs = model.predict_proba(features_scaled)[0]
    species = target_names[pred]
    confidence = probs[pred]
    return species, confidence


# ---------------------------------------------------------------------
# 4. SAVE / LOAD MODEL
# ---------------------------------------------------------------------
def save_model(model, scaler, model_path="iris_model.pkl", scaler_path="iris_scaler.pkl"):
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"\nModel saved to '{model_path}', scaler saved to '{scaler_path}'")


def load_model(model_path="iris_model.pkl", scaler_path="iris_scaler.pkl"):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler


# ---------------------------------------------------------------------
# 5. MAIN
# ---------------------------------------------------------------------
if __name__ == "__main__":
    df, target_names = load_data()

    print("Sample of the dataset:")
    print(df.head(), "\n")

    model, scaler, feature_cols = train_model(df)

    save_model(model, scaler)

    # Test on new, unseen flower measurements
    print("\n=== Testing on New Flowers ===")
    test_flowers = [
        (5.1, 3.5, 1.4, 0.2),   # typical setosa
        (6.0, 2.7, 5.1, 1.6),   # typical versicolor
        (6.9, 3.1, 5.4, 2.1),   # typical virginica
    ]

    for sl, sw, pl, pw in test_flowers:
        species, confidence = predict_flower(model, scaler, target_names, sl, sw, pl, pw)
        print(f"Sepal: {sl}x{sw} cm, Petal: {pl}x{pw} cm -> {species.upper()} ({confidence:.1%} confidence)")