"""
Step 4b: Hyperparameter tuning with NESTED cross-validation.

Why nested CV? If we tune hyperparameters using the same CV folds we
report as our final score, we leak information: the "best" hyperparameters
are chosen partly because they happen to fit those specific folds, so the
reported accuracy is optimistic. Nested CV keeps an outer loop purely for
honest evaluation, and an inner loop (inside GridSearchCV) purely for
tuning - the outer score is never used to pick hyperparameters.

We tune on the two most promising feature sets found in feature_selection.py:
  - the full 6-feature set (baseline comparison)
  - ['X1', 'X3', 'X6'] (best subset found so far)
  - ['X1', 'X5'] (best 2-feature subset found so far)
"""
import warnings

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

df = pd.read_csv("data/ACME-HappinessSurvey2020.csv")
X = df.drop(columns="Y")
y = df["Y"]

# NOTE: only the OUTER loop uses n_jobs=-1. Parallelizing both loops at once
# oversubscribes CPU cores (each outer worker spawns its own inner pool) and
# makes things dramatically slower, not faster.
outer_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)
inner_cv = 3

feature_sets = {
    "all 6 features": list(X.columns),
    "X1,X3,X6": ["X1", "X3", "X6"],
    "X1,X5": ["X1", "X5"],
}

grids = {
    "GradientBoosting": (
        GradientBoostingClassifier(random_state=42),
        {
            "n_estimators": [50, 100],
            "max_depth": [1, 2, 3],
            "learning_rate": [0.05, 0.1, 0.2],
        },
    ),
    "SVM": (
        make_pipeline(StandardScaler(), SVC()),
        {
            "svc__C": [0.1, 1, 10],
            "svc__gamma": ["scale", 0.1, 1],
            "svc__kernel": ["rbf", "linear"],
        },
    ),
    "RandomForest": (
        RandomForestClassifier(random_state=42),
        {
            "n_estimators": [100, 300],
            "max_depth": [2, 3, None],
            "min_samples_leaf": [1, 2, 4],
        },
    ),
}

print(f"{'Feature set':18s} {'Model':16s} {'Nested CV acc (mean +/- std)'}")
print("-" * 70)
for fs_name, cols in feature_sets.items():
    for model_name, (estimator, grid) in grids.items():
        gscv = GridSearchCV(estimator, grid, cv=inner_cv, scoring="accuracy", n_jobs=1)
        scores = cross_val_score(gscv, X[cols], y, cv=outer_cv, scoring="accuracy", n_jobs=-1)
        flag = "  <-- beats 73%" if scores.mean() >= 0.73 else ""
        print(f"{fs_name:18s} {model_name:16s} {scores.mean():.4f} +/- {scores.std():.4f}{flag}")
