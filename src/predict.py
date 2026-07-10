"""
Step 5b: Example inference script - load the saved model and score new
survey responses. This is what the "private test set" evaluation would
look like in practice.

Usage:
    python src/predict.py path/to/new_responses.csv

The input CSV must have at least the columns the model was trained on
(see models/model_metadata.json for the exact feature list). Extra
columns (like Y, if present) are ignored.
"""
import json
import sys

import joblib
import pandas as pd

with open("models/model_metadata.json") as f:
    metadata = json.load(f)
FEATURES = metadata["features"]

model = joblib.load("models/happy_customer_model.joblib")


def predict(df: pd.DataFrame) -> pd.Series:
    return pd.Series(model.predict(df[FEATURES]), index=df.index, name="Y_pred")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/predict.py <path_to_csv>")
        sys.exit(1)

    input_path = sys.argv[1]
    data = pd.read_csv(input_path)
    predictions = predict(data)

    print(predictions.to_string(index=True))

    if "Y" in data.columns:
        from sklearn.metrics import accuracy_score, classification_report

        acc = accuracy_score(data["Y"], predictions)
        print(f"\nAccuracy on provided labels: {acc:.4f}")
        print(classification_report(data["Y"], predictions))
