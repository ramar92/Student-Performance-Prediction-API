"""
app.py
------
FastAPI service that predicts whether a student will Pass or Fail
based on study_hours and attendance(%), using the model trained by
train_model.py.

Run with:
    uvicorn app:app --reload --port 8000

Then open http://127.0.0.1:8000/docs for interactive Swagger UI.
"""

import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

MODEL_PATH = os.path.join("model", "student_model.pkl")
SCALER_PATH = os.path.join("model", "scaler.pkl")

app = FastAPI(
    title="Student Performance Prediction API",
    description="Predicts Pass/Fail outcome from study hours and attendance percentage.",
    version="1.0.0",
)

# Allow calls from any origin (handy for a simple frontend/testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Load model & scaler once at startup ----
model = None
scaler = None


@app.on_event("startup")
def load_artifacts():
    global model, scaler
    if not (os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH)):
        raise RuntimeError(
            "Model files not found. Run 'python train_model.py' first "
            "to train and save the model."
        )
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)


# ---- Request / response schemas ----
class StudentInput(BaseModel):
    study_hours: float = Field(..., ge=0, le=24, description="Hours studied per day (0-24)")
    attendance: float = Field(..., ge=0, le=100, description="Attendance percentage (0-100)")

    class Config:
        json_schema_extra = {
            "example": {"study_hours": 5, "attendance": 78}
        }


class PredictionOutput(BaseModel):
    study_hours: float
    attendance: float
    prediction: str
    pass_probability: float
    fail_probability: float


class BatchInput(BaseModel):
    students: list[StudentInput]


# ---- Routes ----
@app.get("/")
def root():
    return {
        "message": "Student Performance Prediction API",
        "docs": "/docs",
        "endpoints": ["/predict", "/predict/batch", "/health"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionOutput)
def predict(student: StudentInput):
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    X = pd.DataFrame(
        [[student.study_hours, student.attendance]],
        columns=["study_hours", "attendance"],
    )
    X_scaled = scaler.transform(X)

    pred = model.predict(X_scaled)[0]
    proba = model.predict_proba(X_scaled)[0]  # [fail_prob, pass_prob]

    return PredictionOutput(
        study_hours=student.study_hours,
        attendance=student.attendance,
        prediction="Pass" if pred == 1 else "Fail",
        pass_probability=round(float(proba[1]), 4),
        fail_probability=round(float(proba[0]), 4),
    )


@app.post("/predict/batch", response_model=list[PredictionOutput])
def predict_batch(payload: BatchInput):
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    results = []
    for student in payload.students:
        X = pd.DataFrame(
            [[student.study_hours, student.attendance]],
            columns=["study_hours", "attendance"],
        )
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0]
        proba = model.predict_proba(X_scaled)[0]
        results.append(
            PredictionOutput(
                study_hours=student.study_hours,
                attendance=student.attendance,
                prediction="Pass" if pred == 1 else "Fail",
                pass_probability=round(float(proba[1]), 4),
                fail_probability=round(float(proba[0]), 4),
            )
        )
    return results
