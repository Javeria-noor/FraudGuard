"""
data_loader.py
--------------
Loads the Kaggle Credit Card Fraud dataset, runs preprocessing,
and splits into train/test sets ready for model training.

Dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
CSV file: creditcard.csv  (place in the /data folder)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os


def load_data(path: str = "data/creditcard.csv") -> pd.DataFrame:
    """Load the raw CSV and do basic sanity checks."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'.\n"
            "Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
            "Place creditcard.csv inside the data/ folder."
        )
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} transactions")
    print(f"Fraud cases : {df['Class'].sum():,} ({df['Class'].mean()*100:.2f}%)")
    print(f"Legit cases : {(df['Class']==0).sum():,}")
    return df


def preprocess(df: pd.DataFrame):
    """
    Scale Amount and Time, drop nothing else
    (V1-V28 are already PCA-transformed by Kaggle).

    Returns
    -------
    X_train, X_test, y_train, y_test  — after SMOTE on train set
    scaler                             — fitted StandardScaler (save for inference)
    feature_names                      — list of column names
    """
    # Scale Amount and Time so they match V1-V28 magnitude
    scaler = StandardScaler()
    df = df.copy()
    df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
    df["Time_scaled"]   = scaler.fit_transform(df[["Time"]])
    df.drop(columns=["Amount", "Time"], inplace=True)

    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].values
    y = df["Class"].values

    # 80/20 split — stratified to preserve fraud ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # SMOTE: oversample minority (fraud) class in training set only
    print("\nApplying SMOTE to balance training set...")
    sm = SMOTE(random_state=42)
    X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)
    print(f"Training set after SMOTE: {len(X_train_bal):,} samples "
          f"({y_train_bal.sum():,} fraud, {(y_train_bal==0).sum():,} legit)")

    # Save scaler for reuse in the Streamlit app
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    print("Scaler saved → models/scaler.pkl")

    return X_train_bal, X_test, y_train_bal, y_test, scaler, feature_cols
