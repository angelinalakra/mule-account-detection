"""
train_model.py — FraudGuard 360
Trains a Random Forest classifier on the preprocessed data,
evaluates on the held-out test set, and saves the model to models/.
"""

import os
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


def load_processed_data(data_dir: str = "data/processed"):
    """Load the preprocessed numpy arrays."""
    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    y_train = np.load(os.path.join(data_dir, "y_train.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test = np.load(os.path.join(data_dir, "y_test.npy"))
    print(f"[INFO] Loaded training data: {X_train.shape}")
    print(f"[INFO] Loaded test data:     {X_test.shape}")
    return X_train, y_train, X_test, y_test


def train_random_forest(X_train, y_train):
    """Train a Random Forest model."""
    model = RandomForestClassifier(
        n_estimators=100,       # 100 trees — good balance of speed and accuracy
        max_depth=20,           # prevent overfitting on SMOTE data
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,              # use all CPU cores
        class_weight="balanced" # additional weight adjustment for imbalanced data
    )
    print("[INFO] Training Random Forest (100 trees)...")
    model.fit(X_train, y_train)
    print("[INFO] Training complete.")
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model and print metrics."""
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n" + "=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))

    # MVP requirement: at least 90% accuracy
    if accuracy >= 0.90:
        print("[PASS] Model meets the 90% accuracy threshold.")
    else:
        print("[WARN] Model is below the 90% accuracy threshold.")

    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def save_model(model, path: str = "models/random_forest.pkl"):
    """Save trained model to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"[INFO] Model saved to {path}")


def main():
    # 1. Load preprocessed data
    X_train, y_train, X_test, y_test = load_processed_data()

    # 2. Train
    model = train_random_forest(X_train, y_train)

    # 3. Evaluate
    metrics = evaluate_model(model, X_test, y_test)

    # 4. Save
    save_model(model)

    # 5. Save metrics for the API to serve
    joblib.dump(metrics, "models/metrics.pkl")
    print("[INFO] Metrics saved to models/metrics.pkl")


if __name__ == "__main__":
    main()
