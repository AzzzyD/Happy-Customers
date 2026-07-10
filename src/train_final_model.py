"""
Step 5: Train and persist the final production model.

Feature set and model family were chosen based on the cross-validated
search in feature_selection.py and tune_models.py:
  - features: X1 (on-time delivery), X3 (ordered everything wanted),
              X6 (app ease of use)
  - model: SVM (RBF kernel), hyperparameters tuned via GridSearchCV

Once a model family + feature set is chosen via CV, the standard practice
is to refit on ALL available labeled data (not just a train split) before
shipping - CV is for model *selection*, not for holding back data from the
final artifact. The honest performance estimate for this configuration
(~66.6% +/- 8.7%, nested CV, see README) still applies as our expectation
for accuracy on new/unseen data such as the private test set.
"""
import json

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

FEATURES = ["X1", "X3", "X6"]

df = pd.read_csv("data/ACME-HappinessSurvey2020.csv")
X = df[FEATURES]
y = df["Y"]

pipe = make_pipeline(StandardScaler(), SVC())
grid = {
    "svc__C": [0.1, 1, 10],
    "svc__gamma": ["scale", 0.1, 1],
    "svc__kernel": ["rbf", "linear"],
}
search = GridSearchCV(pipe, grid, cv=5, scoring="accuracy")
search.fit(X, y)

print("Best hyperparameters (fit on all available data):", search.best_params_)
print("5-fold CV accuracy during hyperparameter search:", round(search.best_score_, 4))

final_model = search.best_estimator_

joblib.dump(final_model, "models/happy_customer_model.joblib")
with open("models/model_metadata.json", "w") as f:
    json.dump(
        {
            "features": FEATURES,
            "best_params": search.best_params_,
            "honest_nested_cv_accuracy_mean": 0.6664,
            "honest_nested_cv_accuracy_std": 0.0867,
        },
        f,
        indent=2,
    )

print("\nSaved model to models/happy_customer_model.joblib")
print("Saved metadata to models/model_metadata.json")
