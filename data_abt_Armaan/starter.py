"""Minimal training example for any ABT: grouped cross-validation, feature columns only.

Run from the data_abt_Armaan folder:  python starter.py [abt_name]
"""
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GroupKFold, cross_val_score

name = sys.argv[1] if len(sys.argv) > 1 else "abt_zone"
df = pd.read_csv(f"ABTs/{name}.csv")
roles = pd.read_csv(f"ABTs/{name}_columns.csv", index_col=0)["role"]
X = df[roles[roles == "feature"].index]
y = df[roles[roles == "target"].index[0]]
groups = df[roles[roles == "group"].index[0]]
X = pd.get_dummies(X).fillna(X.median(numeric_only=True))   # text columns -> one-hot, gaps -> median
print(name, "rows", len(df), "features", X.shape[1], "target", y.name, "groups", groups.name)
if y.dtype.kind == "f" and y.nunique() > 10:          # angles (abt_gaze): regression, error in degrees
    model, scoring, label = RandomForestRegressor(300, random_state=42), "neg_mean_absolute_error", "mean absolute error"
else:
    model, scoring, label = RandomForestClassifier(300, random_state=42), "accuracy", "accuracy"
score = cross_val_score(model, X, y, groups=groups, cv=GroupKFold(5), scoring=scoring).mean()
print(f"grouped 5-fold {label}:", round(abs(score), 3))
