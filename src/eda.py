"""
Step 1: Exploratory Data Analysis for the Happy Customers survey.

What we want to know before touching any model:
1. How many rows/columns, any missing values?
2. Is the target balanced (roughly equal happy vs unhappy)? This matters
   because a 73% accuracy bar is only impressive if the majority class
   isn't already ~73% of the data.
3. How are X1-X6 distributed (1-5 scale)?
4. How does each Xi correlate with Y individually? Gives us a first hint
   about which questions matter.
"""
import pandas as pd

pd.set_option("display.width", 100)

df = pd.read_csv("data/ACME-HappinessSurvey2020.csv")

print("=== Shape ===")
print(df.shape)

print("\n=== dtypes / missing values ===")
print(df.info())

print("\n=== Target balance (Y) ===")
print(df["Y"].value_counts())
print(df["Y"].value_counts(normalize=True).round(3))

print("\n=== Descriptive stats for X1-X6 ===")
print(df.drop(columns="Y").describe())

print("\n=== Correlation with Y ===")
corr = df.corr(numeric_only=True)["Y"].drop("Y").sort_values(ascending=False)
print(corr)

print("\n=== Full correlation matrix ===")
print(df.corr(numeric_only=True).round(2))
