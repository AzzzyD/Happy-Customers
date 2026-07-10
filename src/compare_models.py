"""
Step 3: Compare several model families on the same repeated-CV protocol.

The point isn't to pick the "best" algorithm blindly - it's to see which
family of decision boundary (linear, distance-based, tree-based, margin-based,
probabilistic) fits this small, noisy survey dataset best. We keep the same
CV protocol as baseline.py so results are directly comparable.
"""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

df = pd.read_csv("data/ACME-HappinessSurvey2020.csv")
X = df.drop(columns="Y")
y = df["Y"]

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=42)

models = {
    "LogisticRegression (C=1)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "LogisticRegression (C=0.1, more reg)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=0.1)),
    "LogisticRegression (C=10, less reg)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=10)),
    "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    "KNN (k=9)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=9)),
    "SVM (linear)": make_pipeline(StandardScaler(), SVC(kernel="linear")),
    "SVM (rbf)": make_pipeline(StandardScaler(), SVC(kernel="rbf")),
    "GaussianNB": make_pipeline(StandardScaler(), GaussianNB()),
    "DecisionTree (depth=3)": DecisionTreeClassifier(max_depth=3, random_state=42),
    "DecisionTree (depth=4)": DecisionTreeClassifier(max_depth=4, random_state=42),
    "RandomForest (200 trees)": RandomForestClassifier(n_estimators=200, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
}

results = []
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    results.append((name, scores.mean(), scores.std()))

results.sort(key=lambda r: r[1], reverse=True)

print(f"{'Model':38s} {'mean acc':>10s} {'std':>8s}")
print("-" * 58)
for name, mean, std in results:
    flag = "  <-- beats 73%" if mean >= 0.73 else ""
    print(f"{name:38s} {mean:10.4f} {std:8.4f}{flag}")
