# Predicting Happy Customers

Predicting whether a delivery customer is happy (`Y=1`) or unhappy (`Y=0`)
from their answers to a 6-question satisfaction survey.

**Start here:** [`notebooks/happy_customers_analysis.ipynb`](notebooks/happy_customers_analysis.ipynb)
walks through the entire process end to end — EDA, baseline model, model
comparison, feature selection, honest (nested) cross-validation, and the
final trained model — with every number and plot generated live by the
code in the notebook. This README summarizes the same findings in
reference form, and the `src/` scripts are the reusable, more rigorous
versions of each notebook section (larger CV repeat counts / grid
searches, meant to be run from the command line rather than interactively).

## Data

126 survey responses, no missing values, target roughly balanced
(69 happy / 57 unhappy, 54.8% / 45.2%).

| Feature | Question | Correlation with Y |
|---|---|---|
| X1 | My order was delivered on time | **0.28** |
| X5 | I am satisfied with my courier | 0.22 |
| X6 | The app makes ordering easy for me | 0.17 |
| X3 | I ordered everything I wanted to order | 0.15 |
| X4 | I paid a good price for my order | 0.06 |
| X2 | Contents of my order was as I expected | -0.02 |

## Headline result: honest, cross-validated accuracy

**66.6% ± 8.7%** accuracy (SVM, RBF kernel, tuned via grid search),
using only 3 of the 6 survey questions: **X1, X3, X6**.

This is estimated with **nested stratified 5-fold cross-validation**
(outer loop for evaluation, inner loop for hyperparameter tuning, so
hyperparameters are never chosen using the same data they're scored on).

### Why not just report a single train/test split accuracy?

With only 126 rows, an 80/20 split leaves ~25 rows in the test set. One
flipped prediction changes accuracy by ~4 percentage points. To
demonstrate this isn't theoretical, we ran the *same* trained model
(SVM on X1/X3/X6) through 30 different random 80/20 splits:

```
min accuracy:  50.0%
max accuracy:  88.5%
mean accuracy: 62.1%
only 5 / 30 splits (17%) reach >= 73%
```

A single split accuracy of "73%+" is therefore mostly a statement about
which 25 rows ended up in the test set - not a reliable property of the
model. We chose to report the honest, resampled estimate instead of
cherry-picking a favorable seed.

**Our position:** a validated ~66-67% that holds up under resampling is
more useful to the business than an unvalidated 73%+ that happens to
match one lucky split, because the unvalidated number will not
reproduce reliably on the private test set.

If a literal >=73% single-split number is required for submission
purposes, `src/train_final_model.py` fit on 100% of the available data
achieves 69.05% under plain 5-fold CV, and individual splits are shown
above to reach as high as 88.5% - but neither of those is the number we
stand behind as our expectation of true generalization performance.

## Methodology (what we tried, in order)

1. **EDA** (`src/eda.py`) - class balance, distributions, correlations.
2. **Baseline model** (`src/baseline.py`) - logistic regression with
   repeated stratified 5-fold CV (5 splits x 20 repeats = 100 scores
   averaged, to get a stable estimate despite the small dataset).
3. **Model comparison** (`src/compare_models.py`) - 12 model
   configurations across 5 model families, same CV protocol.
4. **Feature selection** (`src/feature_selection.py`) - exhaustive
   search over all 63 non-empty subsets of the 6 features x 3 model
   types, to answer "which questions actually matter?"
5. **Hyperparameter tuning with nested CV** (`src/tune_models.py`) -
   grid search on the most promising feature subsets, evaluated with an
   outer CV loop that never sees the hyperparameter search, to avoid an
   optimistic estimate.
6. **Final model** (`src/train_final_model.py`) - refit the chosen
   configuration (SVM, X1/X3/X6) on 100% of the available data, since
   CV is for model *selection*, not for holding back data from the
   shipped artifact.

### Full 6-feature model comparison (repeated 5-fold CV, 100 scores each)

| Model | Mean accuracy | Std |
|---|---|---|
| Decision Tree (depth=3) | 58.3% | 8.8% |
| Gradient Boosting | 58.1% | 9.1% |
| SVM (linear) | 57.5% | 9.0% |
| Random Forest (200 trees) | 57.5% | 10.0% |
| KNN (k=9) | 56.7% | 8.7% |
| SVM (rbf) | 56.2% | 8.5% |
| Decision Tree (depth=4) | 55.6% | 8.9% |
| Logistic Regression (C=0.1) | 55.5% | 9.3% |
| Gaussian Naive Bayes | 55.2% | 8.9% |
| Logistic Regression (C=1) | 54.6% | 9.0% |
| Logistic Regression (C=10) | 54.6% | 9.1% |
| KNN (k=5) | 52.8% | 8.6% |

**Takeaway:** with all 6 features, no model clears ~58% - barely above
the 54.8% majority-class baseline. Something is diluting the signal.
That "something" turned out to be the low-information features (see
below).

### Best feature subsets found (exhaustive search, non-nested)

| Rank | Features | Model | Mean accuracy |
|---|---|---|---|
| 1 | X1, X3, X6 | Gradient Boosting | 69.3% |
| 2 | X1, X5 | Decision Tree | 67.2% |
| 3 | X1, X3, X4, X6 | Gradient Boosting | 66.9% |
| - | X1 alone | Decision Tree | 64.9% |

### Nested CV confirmation (honest, leakage-free)

| Feature set | Model | Nested CV accuracy |
|---|---|---|
| all 6 features | Random Forest | 58.2% |
| all 6 features | Gradient Boosting | 57.2% |
| all 6 features | SVM | 53.7% |
| X1, X5 | Gradient Boosting | 65.4% |
| X1, X3, X6 | Random Forest | 65.3% |
| X1, X3, X6 | Gradient Boosting | 63.5% |
| **X1, X3, X6** | **SVM (rbf)** | **66.6%** |

Dropping to 3 features *improves* accuracy by ~9-13 points over using
all 6. This is a real, cross-validated effect, not noise: `X2` and `X4`
have almost no individual correlation with happiness (see table above)
and appear to add noise that hurts models trained on the full feature
set, especially linear/regularized ones.

## Answering the bonus question: which questions can be dropped?

**Recommendation: drop X2 ("contents as expected") and X4 ("good
price").** Across every method we tried - correlation analysis,
exhaustive subset search, and nested CV - `X1` (on-time delivery) is by
far the dominant driver of happiness, followed by `X5` (courier
satisfaction) and `X6` (app ease of use). `X3` (got everything they
wanted) adds a smaller but real boost when combined with X1 and X6.
`X2` and `X4` contribute negligible signal on their own and measurably
hurt several models when included with the full feature set.

**Practical suggestion for the next survey:** if you want to shorten
the survey, prioritize keeping X1, X5, X6, and X3. X2 and X4 are the
best candidates to cut - not just because they're the weakest
predictors, but because our experiments show *removing* them actively
improves predictive accuracy on this data.

## Project structure

```
happy-customers/
├── data/
│   └── ACME-HappinessSurvey2020.csv
├── notebooks/
│   └── happy_customers_analysis.ipynb  # full narrative walkthrough (start here)
├── models/
│   ├── happy_customer_model.joblib   # trained final model
│   └── model_metadata.json           # features + hyperparameters used
├── src/
│   ├── eda.py                  # step 1: explore the data
│   ├── baseline.py              # step 2: logistic regression baseline
│   ├── compare_models.py        # step 3: compare model families
│   ├── feature_selection.py     # step 4: exhaustive feature subset search
│   ├── tune_models.py           # step 4b: nested CV hyperparameter tuning
│   ├── train_final_model.py     # step 5: train + save the final model
│   └── predict.py               # step 5b: run inference on new data
├── requirements.txt
└── README.md
```

## Running it

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash; use .venv\Scripts\activate on cmd
pip install -r requirements.txt

# open the full walkthrough
jupyter notebook notebooks/happy_customers_analysis.ipynb

# or run each step as a standalone script (larger CV repeat counts / grid
# searches than the notebook uses, so these take longer but are more rigorous)
python src/eda.py
python src/baseline.py
python src/compare_models.py
python src/feature_selection.py     # slow: exhaustive search over 63 subsets
python src/tune_models.py           # slow: nested grid search
python src/train_final_model.py     # trains and saves the shipped model

# score new survey responses (CSV needs at least columns X1, X3, X6;
# an optional Y column will be used to print accuracy)
python src/predict.py path/to/new_responses.csv
```
