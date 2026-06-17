"""
train_models.py
---------------
Trains 4 models on the credit card fraud dataset:
  1. Logistic Regression  (baseline)
  2. Random Forest
  3. XGBoost              (best performer)
  4. Isolation Forest     (unsupervised anomaly detection)

Run:  python train_models.py
All models saved to models/ folder for use in the Streamlit app.
"""

import numpy as np
import pandas as pd
import joblib
import json
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model   import LogisticRegression
from sklearn.ensemble       import RandomForestClassifier, IsolationForest
from sklearn.metrics        import (classification_report, roc_auc_score,
                                    confusion_matrix, precision_score,
                                    recall_score, f1_score)
from xgboost                import XGBClassifier

from utils.data_loader import load_data, preprocess


def evaluate(name: str, model, X_test, y_test, is_anomaly=False):
    """Print and return evaluation metrics for one model."""
    if is_anomaly:
        # IsolationForest returns -1 (anomaly) or +1 (normal)
        raw = model.predict(X_test)
        y_pred = np.where(raw == -1, 1, 0)
        y_score = -model.score_samples(X_test)   # higher = more anomalous
    else:
        y_pred  = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1]

    auc  = roc_auc_score(y_test, y_score)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(f"  AUC-ROC   : {auc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  Confusion Matrix:\n{cm}")

    return {"name": name, "auc": round(auc,4), "precision": round(prec,4),
            "recall": round(rec,4), "f1": round(f1,4),
            "cm": cm.tolist()}


def train():
    # ── Load & preprocess ─────────────────────────────────────────────
    df = load_data("data/creditcard.csv")
    X_train, X_test, y_train, y_test, scaler, feature_cols = preprocess(df)

    os.makedirs("models", exist_ok=True)
    results = []

    # ── 1. Logistic Regression ────────────────────────────────────────
    print("\nTraining Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
    lr.fit(X_train, y_train)
    joblib.dump(lr, "models/logistic_regression.pkl")
    results.append(evaluate("Logistic Regression", lr, X_test, y_test))

    # ── 2. Random Forest ─────────────────────────────────────────────
    print("\nTraining Random Forest (this takes ~1 min)...")
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                 random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    joblib.dump(rf, "models/random_forest.pkl")
    results.append(evaluate("Random Forest", rf, X_test, y_test))

    # ── 3. XGBoost ───────────────────────────────────────────────────
    print("\nTraining XGBoost...")
    fraud_ratio = (y_train == 0).sum() / (y_train == 1).sum()
    xgb = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=fraud_ratio,   # handles class imbalance
        use_label_encoder=False,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1
    )
    xgb.fit(X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False)
    joblib.dump(xgb, "models/xgboost.pkl")
    results.append(evaluate("XGBoost", xgb, X_test, y_test))

    # ── 4. Isolation Forest (unsupervised) ───────────────────────────
    print("\nTraining Isolation Forest (unsupervised)...")
    iso = IsolationForest(n_estimators=100, contamination=0.001,
                          random_state=42, n_jobs=-1)
    iso.fit(X_train)   # trains on ALL features, no labels needed
    joblib.dump(iso, "models/isolation_forest.pkl")
    results.append(evaluate("Isolation Forest", iso, X_test, y_test,
                             is_anomaly=True))

    # ── Save feature column names & results ──────────────────────────
    joblib.dump(feature_cols, "models/feature_cols.pkl")

    with open("models/results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n\nAll models saved to models/")
    print("Run the app:  streamlit run app.py")


if __name__ == "__main__":
    train()
