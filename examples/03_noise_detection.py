"""Auto-falsification demo: feed pure noise → expect verdict NOISE."""
import numpy as np
from nullbic import Dataset, discover, Verdict

rng = np.random.default_rng(7)
n = 400
features = {f"x{i}": rng.normal(0, 1, n) for i in range(5)}
target = rng.normal(0, 1, n)  # PURE noise — independent of features

ds = Dataset("y")
for k in features:
    ds.add_feature(k)
for i in range(n):
    row = [features[k][i] for k in features]
    ds.push_row(row, float(target[i]))

report = discover(ds, n_generations=40, pop_size=200, max_depth=3, seed=11)
print(report.summary())
print(f"\nverdict: {report.verdict.name}")

if report.verdict == Verdict.NOISE:
    print("✓ Correctly identified the data as noise.")
else:
    print("⚠ Verdict was not NOISE — possible false positive (try a different seed).")
