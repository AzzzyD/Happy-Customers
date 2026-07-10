"""
Step 4: Feature selection (the bonus question).

With only 6 candidate features, we don't need an approximate method - we
can brute-force ALL 63 non-empty subsets of {X1..X6} and evaluate each one
with the same repeated stratified CV protocol used before. This gives an
honest, leakage-free answer to: "what is the minimal set of questions that
preserves (or improves) predictive power?"

We evaluate each subset with two model types that did reasonably well in
compare_models.py: Decision Tree (depth=3) and Gradient Boosting, plus
Logistic Regression as an interpretable reference. Whichever subset+model
combination scores highest, and the smallest subset within ~1 std of the
best score, are both reported.
"""
from itertools import combinations

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("data/ACME-HappinessSurvey2020.csv")
X = df.drop(columns="Y")
y = df["Y"]
features = list(X.columns)

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)

model_builders = {
    "DecisionTree(d=3)": lambda: DecisionTreeClassifier(max_depth=3, random_state=42),
    "GradientBoosting": lambda: GradientBoostingClassifier(random_state=42),
    "LogisticRegression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
}

results = []
for r in range(1, len(features) + 1):
    for subset in combinations(features, r):
        subset = list(subset)
        for model_name, build in model_builders.items():
            scores = cross_val_score(build(), X[subset], y, cv=cv, scoring="accuracy")
            results.append((subset, model_name, scores.mean(), scores.std()))

results.sort(key=lambda r: r[2], reverse=True)

print("=== Top 15 (subset, model) combinations by mean CV accuracy ===")
for subset, model_name, mean, std in results[:15]:
    print(f"{mean:.4f} (+/-{std:.4f})  {model_name:20s}  {subset}")

best_mean = results[0][2]
print(f"\nBest achievable mean CV accuracy: {best_mean:.4f}")

# Smallest subset (fewest features) that lands within 1 std dev of the best
best_std = results[0][3]
threshold = best_mean - best_std
candidates = [r for r in results if r[2] >= threshold]
candidates.sort(key=lambda r: (len(r[0]), -r[2]))
print(f"\n=== Smallest subsets within 1 std of the best score (>= {threshold:.4f}) ===")
for subset, model_name, mean, std in candidates[:10]:
    print(f"{mean:.4f} (+/-{std:.4f})  n_features={len(subset)}  {model_name:20s}  {subset}")
