"""
preprocessing.py — FraudGuard 360
Loads creditcard.csv, scales the 'Amount' and 'Time' features,
applies SMOTE to handle class imbalance, and saves the processed
train/test splits to data/processed/.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib


def load_data(filepath: str) -> pd.DataFrame:
    """Load the raw credit card dataset."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}. "
            "Download it from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud "
            "and place creditcard.csv inside the data/ folder."
        )
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"[INFO] Fraud cases: {df['Class'].sum()} / {len(df)} "
          f"({df['Class'].mean() * 100:.3f}%)")
    return df


def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Scale 'Amount' and 'Time' columns using StandardScaler.
    V1-V28 are already PCA-transformed and scaled in the original dataset.
    """
    scaler_amount = StandardScaler()
    scaler_time = StandardScaler()

    df = df.copy()
    df['Amount'] = scaler_amount.fit_transform(df[['Amount']])
    df['Time'] = scaler_time.fit_transform(df[['Time']])

    # Save scalers for inference later
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler_amount, "models/scaler_amount.pkl")
    joblib.dump(scaler_time, "models/scaler_time.pkl")
    print("[INFO] Scaled 'Amount' and 'Time'. Scalers saved to models/")

    return df


def apply_smote(X_train: np.ndarray, y_train: np.ndarray):
    """Apply SMOTE to oversample the minority (fraud) class."""
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    print(f"[INFO] Before SMOTE: {np.bincount(y_train)}")
    print(f"[INFO] After  SMOTE: {np.bincount(y_resampled)}")
    return X_resampled, y_resampled


def preprocess(data_path: str = "data/creditcard.csv"):
    """Full preprocessing pipeline."""
    # 1. Load
    df = load_data(data_path)

    # 2. Scale
    df = scale_features(df)

    # 3. Split features / target
    X = df.drop("Class", axis=1).values
    y = df["Class"].values

    # 4. Train-test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"[INFO] Train set: {X_train.shape[0]} samples")
    print(f"[INFO] Test  set: {X_test.shape[0]} samples")

    # 5. SMOTE on training data only
    X_train_res, y_train_res = apply_smote(X_train, y_train)

    # 6. Save processed data
    os.makedirs("data/processed", exist_ok=True)
    np.save("data/processed/X_train.npy", X_train_res)
    np.save("data/processed/y_train.npy", y_train_res)
    np.save("data/processed/X_test.npy", X_test)
    np.save("data/processed/y_test.npy", y_test)

    # Also save feature names for reference
    feature_names = df.drop("Class", axis=1).columns.tolist()
    joblib.dump(feature_names, "data/processed/feature_names.pkl")

    print("[INFO] Processed data saved to data/processed/")
    return X_train_res, y_train_res, X_test, y_test


if __name__ == "__main__":
    preprocess()
