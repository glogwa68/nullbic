"""nullbic CLI — `nullbic data.csv target_col`."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import Dataset, DiscoverConfig, Verdict, discover


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="nullbic",
        description="Symbolic regression with auto-falsification ΔBIC.",
    )
    p.add_argument("csv", type=Path, help="CSV file with a header row")
    p.add_argument("target", type=str, help="Name of the column to predict")
    p.add_argument("--gens", type=int, default=40, dest="n_generations")
    p.add_argument("--pop", type=int, default=200, dest="pop_size")
    p.add_argument("--depth", type=int, default=4, dest="max_depth")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-frac", type=float, default=0.2, dest="test_frac")
    p.add_argument("--json", type=Path, default=None, help="Also write JSON report here")
    args = p.parse_args(argv)

    ds = Dataset.from_csv(args.csv, args.target)
    sys.stderr.write(
        f"loaded {len(ds)} rows, {len(ds.feature_names)} features → "
        f"target '{ds.target_name}'\n"
    )

    cfg = DiscoverConfig(
        n_generations=args.n_generations,
        pop_size=args.pop_size,
        max_depth=args.max_depth,
        seed=args.seed,
        test_frac=args.test_frac,
    )
    rep = discover(ds, cfg)
    print(rep.summary())
    print(f"\nverdict : {rep.verdict.name}")
    print(f"n_train = {rep.n_train}  n_test = {rep.n_test}  wall = {rep.wall_clock_ms} ms")

    if args.json:
        args.json.write_text(rep.raw_json)
        sys.stderr.write(f"wrote {args.json}\n")

    return 0 if rep.verdict != Verdict.NOISE else 1


if __name__ == "__main__":
    raise SystemExit(main())
