"""Check that the optional design check changes and restores settings correctly."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from gravity_trade.config import CONFIG, load_config
from gravity_trade.design_check import applied, design_sensitivity, design_values
from gravity_trade.preprocessing import CATEGORICAL, FEATURES


@pytest.mark.parametrize(
    ("design", "expected"),
    [
        ({"name": "Main"}, {}),
        ({"name": "Five folds", "folds": 5}, {"folds": 5}),
        ({"name": "All pairs", "tuning_fraction": 1.0}, {"tuning_fraction": 1.0}),
        ({"name": "Small stop", "stopping_size": 0.1}, {"stopping_size": 0.1}),
        ({"name": "More trials", "trials": 60}, {"trials": 60}),
        (
            {"name": "Unset", "folds": None, "tuning_fraction": None},
            {},
        ),
    ],
    ids=["main", "folds", "fraction", "stopping", "trials", "none-values"],
)
def test_applied_changes_and_restores(
    design: dict[str, object], expected: dict[str, object]
) -> None:
    """Change only the named settings, then restore every one of them."""
    before = design_values()
    lgbm = CONFIG["lgbm"]
    with applied(design) as values:
        assert values == {**before, **expected}
        assert CONFIG["lgbm"] is lgbm
    assert design_values() == before


def test_applied_restores_after_error() -> None:
    """Restore the settings even when a design run fails."""
    before = design_values()
    with pytest.raises(RuntimeError), applied({"name": "Broken", "folds": 7}):
        raise RuntimeError
    assert design_values() == before


def test_applied_rejects_unknown_settings() -> None:
    """Refuse settings the design check does not know how to change."""
    with (
        pytest.raises(ValueError, match="trial"),
        applied({"name": "Typo", "trial": 5}),
    ):
        pass


def test_design_sensitivity_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """Score both models under the main and one alternative design."""
    rng = np.random.default_rng(7)
    n = 400
    data = pd.DataFrame({name: rng.normal(size=n) for name in FEATURES})
    for name in set(CATEGORICAL) & set(data):
        data[name] = np.where(np.arange(n) % 2, "1", "0")
    data["year"] = 2000 + np.arange(n) % 4
    data["iso3_o"] = np.where(np.arange(n) % 2, "AAA", "BBB")
    data["iso3_d"] = np.where(np.arange(n) % 3, "CCC", "DDD")
    data["pair_id"] = np.repeat(np.arange(n // 4), 4)
    data["log_trade"] = data.log_gdp_o_lag - data.log_dist
    train, test = data.iloc[:320], data.iloc[320:]
    monkeypatch.setitem(CONFIG, "tuning_fraction", 1.0)
    monkeypatch.setitem(CONFIG["glm"], "alpha", [0.001])
    monkeypatch.setitem(CONFIG["glm"], "l1_ratio", [0.5])
    monkeypatch.setitem(CONFIG["glm"], "n_knots", [3])
    for key, value in (
        ("trials", 2),
        ("max_estimators", 10),
        ("stopping_rounds", 2),
        ("threads", 1),
    ):
        monkeypatch.setitem(CONFIG["lgbm"], key, value)
    before = design_values()

    table = design_sensitivity(train, test, [{"name": "Two folds", "folds": 2}])

    assert table[["design", "model"]].values.tolist() == [
        ["Main design", "GLM"],
        ["Main design", "LGBM"],
        ["Two folds", "GLM"],
        ["Two folds", "LGBM"],
    ]
    assert table.folds.tolist() == [CONFIG["folds"]] * 2 + [2, 2]
    assert np.isfinite(table[["cv_mse", "r2", "mse"]]).all().all()
    lgbm = table.loc[table.model.eq("LGBM"), "fold_iterations"].map(json.loads)
    assert lgbm.map(len).tolist() == [CONFIG["folds"], 2]
    assert design_values() == before


@pytest.mark.parametrize(
    ("designs", "valid"),
    [
        (None, True),
        ([{"name": "Five folds", "folds": 5}], True),
        ([{"name": "Bad folds", "folds": 1}], False),
        ([{"name": "No trials", "trials": 0}], False),
        ([{"name": "Typo", "fold": 5}], False),
    ],
    ids=["section-absent", "valid", "too-few-folds", "zero-trials", "misspelled"],
)
def test_design_config(
    tmp_path: Path, designs: list[dict[str, object]] | None, valid: bool
) -> None:
    """Keep the section optional and reject invalid alternative designs."""
    settings = {key: value for key, value in CONFIG.items() if key != "design_check"}
    if designs is not None:
        settings["design_check"] = designs
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    if valid:
        assert load_config(path)["design_check"] == [
            {
                "folds": None,
                "tuning_fraction": None,
                "stopping_size": None,
                "trials": None,
                **item,
            }
            for item in designs or []
        ]
    else:
        with pytest.raises(ValidationError):
            load_config(path)
