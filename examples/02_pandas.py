"""Pandas integration: discover from a DataFrame."""
import pandas as pd
from nullbic import Dataset, discover

# Build a synthetic dataset where y depends non-linearly on two features.
import numpy as np
rng = np.random.default_rng(0)
n = 400
a = rng.uniform(0.5, 2.0, n)
b = rng.uniform(-1.0, 1.0, n)
noise = rng.normal(0, 0.05, n)
y = np.sqrt(a) + 0.3 * b * b + noise
df = pd.DataFrame({"a": a, "b": b, "y": y})
print(df.head())

ds = Dataset.from_pandas(df, target="y")
report = discover(ds, n_generations=60, pop_size=300, max_depth=4, seed=42)
print()
print(report.summary())
print(f"\nverdict: {report.verdict.name}")
