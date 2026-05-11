"""Smoke tests — exercise the core API end-to-end."""
import pytest
from nullbic import Dataset, DiscoverConfig, Verdict, discover


def _build_toy_linear(n=80):
    ds = Dataset("y")
    ds.add_feature("x")
    for i in range(n):
        x = i / 10.0
        ds.push_row([x], 2.0 * x + 3.0)
    return ds


def test_import():
    import nullbic
    assert hasattr(nullbic, "discover")
    assert hasattr(nullbic, "Dataset")
    assert hasattr(nullbic, "Verdict")


def test_dataset_construction():
    ds = _build_toy_linear(50)
    assert len(ds) == 50
    assert ds.feature_names == ["x"]
    assert ds.target_name == "y"


def test_discover_finds_signal_on_linear():
    ds = _build_toy_linear(120)
    rep = discover(ds, n_generations=20, pop_size=120, max_depth=3, seed=1)
    # Linear should be unbeatable on a literally linear dataset → expect
    # ΔBIC_linear ≈ 0 or positive (formula matches linear or is worse).
    # But ΔBIC_const must be strongly negative.
    assert rep.delta_bic_const < -50, rep.summary()
    assert rep.formula  # non-empty
    assert rep.bic > -1e10  # finite


def test_noise_rejected():
    """Pure-noise target should not be classified STRONG."""
    import random
    random.seed(13)
    ds = Dataset("y")
    for f in ["a", "b", "c"]:
        ds.add_feature(f)
    for _ in range(300):
        row = [random.gauss(0, 1) for _ in range(3)]
        y = random.gauss(0, 1)
        ds.push_row(row, y)
    rep = discover(ds, n_generations=20, pop_size=120, max_depth=3, seed=99)
    assert rep.verdict != Verdict.STRONG, (
        f"false STRONG verdict on noise: {rep.summary()}"
    )


def test_config_override():
    ds = _build_toy_linear(40)
    rep = discover(ds, n_generations=5, pop_size=30, seed=7)
    assert rep is not None
    assert rep.n_train + rep.n_test == 40


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_repeatable_with_seed(seed):
    ds = _build_toy_linear(60)
    a = discover(ds, n_generations=10, pop_size=50, seed=seed)
    ds2 = _build_toy_linear(60)
    b = discover(ds2, n_generations=10, pop_size=50, seed=seed)
    assert a.formula == b.formula
    assert a.bic == b.bic


def test_dataset_context_manager():
    with _build_toy_linear(20) as ds:
        assert len(ds) == 20
