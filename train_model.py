"""
train_model.py
----------------
Trains a Logistic Regression classifier on the student performance
dataset (study_hours, attendance -> result) and saves the fitted
model + scaler to disk so the FastAPI app can load them at runtime.

Run once with:  python train_model.py
"""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

DATA_PATH = os.path.join("data", "student_data.csv")
MODEL_PATH = os.path.join("model", "student_model.pkl")
SCALER_PATH = os.path.join("model", "scaler.pkl")


def main():
    # 1. Load data
    df = pd.read_csv(DATA_PATH)

    # 2. Features / target
    X = df[["study_hours", "attendance"]]
    y = (df["result"] == "Pass").astype(int)  # Pass=1, Fail=0

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 4. Scale features (helps logistic regression converge cleanly)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Train model
    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)

    # 6. Evaluate
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.2%}")
    print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

    # 7. Save model + scaler
    os.makedirs("model", exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved scaler to {SCALER_PATH}")


if __name__ == "__main__":
    main()
