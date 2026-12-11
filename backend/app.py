import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request

# Importing prepare_features also makes it available for unpickling the pipeline
from preprocessing import BINARY_COLS, RAW_FEATURES, prepare_features  # noqa: F401

MODEL_PATH = os.getenv("MODEL_PATH", "best_model.joblib")
THRESHOLD = 0.5  # probability at or above which a lead is flagged as likely to convert
model = joblib.load(MODEL_PATH)

NUMERIC_FIELDS = ["age", "website_visits", "time_spent_on_website", "page_views_per_visit"]
ALLOWED_VALUES = {
    "current_occupation": {"Professional", "Unemployed", "Student"},
    "first_interaction": {"Website", "Mobile App"},
    "profile_completed": {"Low", "Medium", "High"},
    "last_activity": {"Email Activity", "Phone Activity", "Website Activity"},
    **{col: {"Yes", "No"} for col in BINARY_COLS},
}

app = Flask(__name__)


def validate(payload):
    """Return a list of readable problems with the payload (empty list if valid)."""
    errors = [f"missing field: {col}" for col in RAW_FEATURES if col not in payload]
    if errors:
        return errors
    for col in NUMERIC_FIELDS:
        try:
            float(payload[col])
        except (TypeError, ValueError):
            errors.append(f"{col} must be a number")
    for col, allowed in ALLOWED_VALUES.items():
        if str(payload[col]) not in allowed:
            errors.append(f"{col} must be one of {sorted(allowed)}")
    return errors


@app.get("/")
def health():
    return jsonify(status="ok", model="ExtraaLearn lead conversion", input_fields=RAW_FEATURES)


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Request body must be a JSON object."), 400

    errors = validate(payload)
    if errors:
        return jsonify(error="Invalid input", details=errors), 400

    row = {col: payload[col] for col in RAW_FEATURES}
    for col in NUMERIC_FIELDS:
        row[col] = float(row[col])
    X = pd.DataFrame([row], columns=RAW_FEATURES)

    probability = float(model.predict_proba(X)[0, 1])
    return jsonify(
        converted=int(probability >= THRESHOLD),
        conversion_probability=round(probability, 4),
        threshold=THRESHOLD,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", 7860)))
