# Student Performance Prediction API

A FastAPI service that predicts whether a student will **Pass** or **Fail**
based on `study_hours` and `attendance (%)`, trained on the provided dataset
using a Logistic Regression classifier (scikit-learn).

## Project structure

```
student_performance_api/
├── data/
│   └── student_data.csv      # training dataset (40 rows)
├── model/
│   ├── student_model.pkl     # trained LogisticRegression model (generated)
│   └── scaler.pkl            # fitted StandardScaler (generated)
├── train_model.py            # trains the model and saves it to /model
├── app.py                    # FastAPI application
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## 1. Train the model

```bash
python train_model.py
```

This reads `data/student_data.csv`, trains a Logistic Regression model
(with an 80/20 train/test split), prints accuracy + classification report,
and saves `model/student_model.pkl` and `model/scaler.pkl`.

Current run achieves **~87% test accuracy** on this dataset.

## 2. Run the API

```bash
uvicorn app:app --reload --port 8000
```

Open **http://127.0.0.1:8000/docs** for interactive Swagger UI.

## Endpoints

| Method | Path             | Description                              |
|--------|------------------|-------------------------------------------|
| GET    | `/`              | API info                                  |
| GET    | `/health`        | Health check / model-loaded status        |
| POST   | `/predict`       | Predict Pass/Fail for a single student    |
| POST   | `/predict/batch` | Predict Pass/Fail for a list of students  |

### Example: single prediction

Request:
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"study_hours": 5, "attendance": 78}'
```

Response:
```json
{
  "study_hours": 5.0,
  "attendance": 78.0,
  "prediction": "Pass",
  "pass_probability": 0.778,
  "fail_probability": 0.222
}
```

### Example: batch prediction

Request:
```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"students": [{"study_hours": 1, "attendance": 40}, {"study_hours": 8, "attendance": 98}]}'
```

Response:
```json
[
  {"study_hours": 1.0, "attendance": 40.0, "prediction": "Fail", "pass_probability": 0.0022, "fail_probability": 0.9978},
  {"study_hours": 8.0, "attendance": 98.0, "prediction": "Pass", "pass_probability": 0.9969, "fail_probability": 0.0031}
]
```

## Notes / possible extensions

- Swap `LogisticRegression` for `RandomForestClassifier` or `XGBoost` in
  `train_model.py` if you want to experiment with other models — the API
  layer doesn't need to change since it just loads whatever is saved to
  `model/student_model.pkl`.
- Add a `/retrain` endpoint that accepts a new CSV upload and re-trains
  the model on the fly.
- Add authentication (API key / OAuth) before deploying publicly.
- Persist predictions to a database for monitoring/drift detection.
