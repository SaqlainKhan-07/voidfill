import numpy as np
import pandas as pd

from voidfill import SmartImputer

rng = np.random.default_rng(0)
n = 500
age = rng.normal(40, 10, n)
data = pd.DataFrame({
    "age": age,
    "salary": 1000 * age + rng.normal(0, 8000, n),      # related to age
    "height": rng.normal(170, 8, n),                     # unrelated
    "city": rng.choice(["Hyderabad", "Pune", "Delhi"], size=n, p=[0.5, 0.3, 0.2]),
})
damaged = data.copy()
for col in ["salary", "height", "city"]:
    damaged.loc[rng.random(n) < 0.15, col] = np.nan

imputer = SmartImputer(random_state=0)
filled = imputer.fit_transform(damaged)

print(imputer.report_)          # what was chosen for each column, and why
print(imputer.summary())        # the same as a table
print(imputer.report_.columns["salary"].scores_frame())   # every candidate's score
print("gaps left:", int(filled.isna().sum().sum()))
