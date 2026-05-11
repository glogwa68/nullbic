"""nullbic — Symbolic regression with automatic null-baseline ΔBIC.

Find formulas AND prove they're not noise.

Quick start
-----------

    >>> from nullbic import Dataset, discover
    >>> ds = Dataset.from_csv("data.csv", target="y")
    >>> report = discover(ds, n_generations=40)
    >>> print(report.summary())
    >>> report.is_real_signal()
    True

Pandas
------

    >>> from nullbic import Dataset, discover
    >>> import pandas as pd
    >>> df = pd.read_csv("data.csv")
    >>> ds = Dataset.from_pandas(df, target="y")
    >>> report = discover(ds)

The report always carries ΔBIC vs F=const, F=linear, and a shuffled-target
control. Verdict is one of NOISE / WEAK / STRONG.
"""

from .core import (
    Dataset,
    DiscoverConfig,
    DiscoverReport,
    Verdict,
    discover,
)

__version__ = "0.1.0"

__all__ = [
    "Dataset",
    "DiscoverConfig",
    "DiscoverReport",
    "Verdict",
    "discover",
    "__version__",
]
