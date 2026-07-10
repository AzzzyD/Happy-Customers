"""
Step 2: Baseline model.

Why logistic regression first?
- It's simple and interpretable (coefficients tell us direction/strength
  of each question's effect on happiness) - good for a first benchmark
  and for building intuition before trying black-box models.
- With only 126 rows, a complex model is likely to overfit anyway.

Why RepeatedStratifiedKFold instead of a single train_test_split?
- 126 rows is small. A single 80/20 split leaves ~25 test rows, so
  accuracy can jump by +/- 1 wrong prediction = +/- 4 percentage points
  just from random luck of the split. Repeating stratified k-fold many
  times and averaging gives a far more reliable estimate of how the
  model will really perform on unseen (private test set) data.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/ACME-HappinessSurvey2020.csv")
X = df.drop(columns="Y")
y = df["Y"]

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")

print(f"Logistic Regression - Repeated 5-fold CV accuracy:")
print(f"  mean = {scores.mean():.4f}")
print(f"  std  = {scores.std():.4f}")
print(f"  min/max = {scores.min():.4f} / {scores.max():.4f}")

# Fit on ALL data once, just to inspect coefficients for interpretability.
model.fit(X, y)
logreg = model.named_steps["logisticregression"]
coefs = pd.Series(logreg.coef_[0], index=X.columns).sort_values(key=abs, ascending=False)
print("\nStandardized coefficients (bigger |value| = bigger effect on happiness):")
print(coefs.round(3))
