"""Check grouped calibration behavior at tied predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gravity_trade.evaluation import calibration_table


def test_constant_predictions() -> None:
    """Keep a single calibration bin for constant predictions."""
    result = calibration_table(np.array([1.0, 3.0]), np.array([4.0, 4.0]))
    assert result.iloc[0].to_dict() == pytest.approx({"actual": 2.0, "prediction": 4.0})


def test_calibration_uses_predicted_quantile_order() -> None:
    """Preserve observation/prediction alignment while grouping unsorted rows."""
    predicted = np.arange(20.0)[::-1]
    actual = 2 * predicted + 1
    result = calibration_table(actual, predicted)
    assert len(result) == 20
    assert result.actual.to_list() == list(2 * np.arange(20.0) + 1)


def test_ale_centers_on_occupied_bins() -> None:
    """Handle ties and gaps without misaligning local effect coordinates."""
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline

    from gravity_trade.evaluation import accumulated_local_effects

    sample = pd.DataFrame(
        {"remoteness_o": np.repeat([1.0, 2.0, 4.0, 8.0], [8, 5, 4, 8])}
    )
    model = Pipeline([("linear", LinearRegression())]).fit(
        sample, 2 * sample.remoteness_o
    )
    output = accumulated_local_effects(sample, {"linear": model}, "remoteness_o")
    assert len(output) > 1
    assert output.effect.is_monotonic_increasing
    sample["remoteness_o"] = 1
    assert accumulated_local_effects(sample, {"linear": model}, "remoteness_o").empty


def test_normalized_gini_oracle_random_and_reversed() -> None:
    """Check the oracle, all-tied random expectation, and reversed ranking."""
    from gravity_trade.evaluation import normalized_gini

    amounts = np.array([1.0, 2.0, 10.0, 20.0])
    assert normalized_gini(amounts, amounts) == pytest.approx(1)
    assert normalized_gini(amounts, np.ones(len(amounts))) == pytest.approx(0)
    assert normalized_gini(amounts, -amounts) == pytest.approx(-1)


def test_dalex_matches_handwritten_lightgbm_pdp() -> None:
    """Verify the same predictions, rows, and grid using both PDP implementations."""
    import pandas as pd
    from lightgbm import LGBMRegressor
    from sklearn.pipeline import Pipeline

    from gravity_trade.model_checks import validate_dalex_pdp

    values = pd.DataFrame({"log_dist": np.linspace(1, 7, 100)})
    response = np.cos(values.log_dist)
    model = Pipeline(
        [("trees", LGBMRegressor(n_estimators=12, verbosity=-1, n_jobs=1))]
    )
    model.fit(values, response)
    checked = validate_dalex_pdp(model, values.assign(log_trade=response))
    assert len(checked) == 16
    assert checked.absolute_difference.max() < 1e-9


def test_stopping_point_detects_late_improvement() -> None:
    """Check that the traced path can improve after a larger delta's stop."""
    from gravity_trade.model_checks import stopping_point

    losses = np.array([1.0, 0.999, 0.998, 0.997, 0.996, 0.995])
    assert stopping_point(losses, 2, 0.002) == (1, 3)
    assert stopping_point(losses, 2, 0) == (6, 6)


def test_stopping_rules_replay_each_patience() -> None:
    """Check the patience table on a curve with a late, small improvement."""
    from gravity_trade.model_checks import PATIENCE_CHECKS, stopping_rules

    losses = np.r_[np.linspace(2.0, 1.0, 30), np.full(30, 1.0), 0.99, np.full(70, 1.0)]
    table = stopping_rules(losses, 35, 0.0)
    assert set(table.patience) == {*PATIENCE_CHECKS, 35}
    assert table.loc[table.patience.eq(35), "min_delta"].tolist() == [0.0, 0.002]
    by_patience = table.loc[table.min_delta.eq(0)].set_index("patience")
    # Short patience stops on the plateau; patience 35 or more reaches tree 61.
    assert by_patience.loc[20, "best_iteration"] == 30
    assert by_patience.loc[20, "gap_to_curve_best"] == pytest.approx(0.01)
    assert by_patience.loc[35, "best_iteration"] == 61
    assert by_patience.loc[100, "best_iteration"] == 61
    assert by_patience.loc[100, "gap_to_curve_best"] == 0


def test_calibration_and_ale_figures(tmp_path: Path) -> None:
    """Check that the calibration and ALE figures are drawn from saved tables."""
    from gravity_trade.plotting import plot_ale, plot_calibration

    grid = np.linspace(0.0, 1.0, 5)
    pd.concat(
        pd.DataFrame({"bin": range(5), "actual": grid, "prediction": grid, "model": m})
        for m in ("GLM", "LGBM")
    ).to_csv(tmp_path / "calibration.csv")
    pd.concat(
        pd.DataFrame({"model": m, "log_dist": grid, "effect": -grid})
        for m in ("GLM", "LGBM")
    ).to_csv(tmp_path / "ale_distance.csv", index=False)
    pd.concat(
        pd.DataFrame({"model": "LGBM", "feature": f, "value": grid, "effect": grid})
        for f in ("remoteness_o", "remoteness_d")
    ).to_csv(tmp_path / "ale_remoteness.csv", index=False)
    plot_calibration(tmp_path)
    plot_ale(tmp_path)
    assert (tmp_path / "calibration.png").stat().st_size > 0
    assert (tmp_path / "ale.png").stat().st_size > 0


def test_grouped_errors_draws_year_errors(tmp_path: Path) -> None:
    """Save the subgroup tables, the bootstrap interval and both error figures."""
    from gravity_trade.evaluation import grouped_errors

    rng = np.random.default_rng(0)
    rows = 60
    combined = pd.DataFrame(
        {
            "pair": np.repeat(np.arange(12), 5),
            "year": np.tile(np.arange(2000, 2005), 12),
            "distance": rng.normal(8, 1, rows),
            "gdp": rng.normal(17, 2, rows),
            "actual": rng.normal(5, 2, rows),
        }
    )
    combined["GLM"] = combined.actual + rng.normal(0, 1, rows)
    combined["LGBM"] = combined.actual + rng.normal(0, 0.5, rows)
    grouped_errors(combined, tmp_path, rng)
    for name in (
        "errors_year.csv",
        "errors_distance_bin.csv",
        "bootstrap.csv",
        "year_errors.png",
        "cell_errors.png",
    ):
        assert (tmp_path / name).stat().st_size > 0


def test_interaction_strength_separates_additive_and_product_models() -> None:
    """Score zero interaction for a sum and a clear one for a product."""
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer

    from gravity_trade.model_checks import interaction_strength

    rng = np.random.default_rng(0)
    sample = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
    additive = Pipeline([("linear", LinearRegression())]).fit(
        sample, sample.a + sample.b
    )
    product = Pipeline(
        [
            ("expand", FunctionTransformer(lambda x: x.assign(ab=x.a * x.b))),
            ("linear", LinearRegression()),
        ]
    ).fit(sample, sample.a + sample.b + sample.a * sample.b)
    result = interaction_strength(
        {"additive": additive, "product": product}, sample, (("a", "b"),)
    ).set_index("model")
    assert result.loc["additive", "h_squared"] == pytest.approx(0, abs=1e-12)
    assert result.loc["product", "h_squared"] > 0.1
    assert result["rows"].eq(40).all()
