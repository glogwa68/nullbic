"""Toy example: discover y = 2x² + 3 from synthetic data."""
from nullbic import Dataset, discover

ds = Dataset("y")
ds.add_feature("x")
for i in range(100):
    x = (i - 50) / 10.0
    ds.push_row([x], 2.0 * x * x + 3.0)

report = discover(ds, n_generations=50, pop_size=200, max_depth=3, seed=1)
print(report.summary())
print(f"\nverdict: {report.verdict.name}")
print(f"is_real_signal: {report.is_real_signal()}")
