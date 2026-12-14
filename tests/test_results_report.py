"""Check the helpers that tidy saved results for the results notebook."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from gravity_trade import results_report
from gravity_trade.paths import MODEL_RESULTS

NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "executed" / "model_results.ipynb"


def test_glm_search_reads_both_rounds() -> None:
    """Turn negative GridSearchCV scores into MSE and keep the round order."""
    cv = pd.DataFrame(
        {
            "param_estimator__alpha": [1e-4, 1e-5, 1e-6],
            "param_estimator__l1_ratio": [0.2, 0.2, 0.0],
            "split0_test_score": [-5.0, -4.0, -4.5],
            "split1_test_score": [-5.0, -4.2, -4.5],
            "mean_test_score": [-5.0, -4.1, -4.5],
            "rank_test_score": [3, 1, 2],
            "stage": ["initial", "initial", "boundary_extension"],
        }
    )
    table = results_report.glm_search(cv)
    assert table["round"].to_list() == [1, 1, 2]
    assert table.cv_mse.to_list() == [4.1, 5.0, 4.5]
    assert table.fold_2_mse.iloc[0] == 4.2
    assert table.selected.to_list() == [True, False, False]


def test_optuna_search_carries_best_score_over_pruned_trials() -> None:
    """Ignore pruned scores when tracking the best complete trial."""
    cv = pd.DataFrame(
        {
            "number": [0, 1, 2, 3],
            "value": [4.3, 4.1, 4.2, 4.25],
            "params_num_leaves": [31, 63, 127, 255],
            "user_attrs_fold_iterations": ["[10, 12]", "[9]", "[11, 13]", "[8, 9]"],
            "user_attrs_fold_mse": ["[4.3, 4.3]", "[4.1]", "[4.2, 4.2]", "[4.3, 4.2]"],
            "state": ["COMPLETE", "PRUNED", "COMPLETE", "COMPLETE"],
        }
    )
    table = results_report.optuna_search(cv)
    assert table.best_so_far.to_list() == [4.3, 4.3, 4.2, 4.2]
    assert table.folds_scored.to_list() == [2, 1, 2, 2]
    assert table.fold_iterations.iloc[0] == [10, 12]


@pytest.mark.parametrize(
    ("value", "log", "expected"),
    [(0.01, True, 0.0), (0.1, True, 0.5), (1.0, True, 1.0), (75, False, 0.75)],
)
def test_search_position(value: float, log: bool, expected: float) -> None:
    """Place values on a linear or log scale between the bounds."""
    lower, upper = (0.01, 1.0) if log else (0, 100)
    position = results_report.search_position(value, lower, upper, log)
    assert position == pytest.approx(expected)


def test_lgbm_positions_include_tree_count() -> None:
    """Report the number of trees against the estimator cap."""
    settings = {
        "learning_rate": [0.01, 0.1],
        "min_child_weight": [0.1, 10.0],
        "max_estimators": 1000,
    }
    table = results_report.lgbm_positions(
        {"learning_rate": 0.01, "min_child_weight": 1.0, "n_estimators": 250}, settings
    )
    assert table.position.to_dict() == pytest.approx(
        {"learning_rate": 0.0, "min_child_weight": 0.5, "n_estimators": 0.25}
    )
    assert table.loc["learning_rate", "scale"] == "log"


def test_grouped_errors_order_intervals_numerically() -> None:
    """Sort interval labels by their left edge rather than as text."""
    columns = pd.MultiIndex.from_product(
        [["GLM_sqerr", "LGBM_sqerr"], ["size", "mean"]]
    )
    table = pd.DataFrame(
        [[5, 3.0, 5, 2.0], [4, 6.0, 4, 4.5]],
        index=pd.Index(["(10.5, 20.0]", "(9.0, 10.5]"], name="bin"),
        columns=columns,
    )
    flat = results_report.grouped_errors(table)
    assert flat.index.to_list() == ["(9.0, 10.5]", "(10.5, 20.0]"]
    assert flat.gap.to_list() == [1.5, 1.0]


def test_design_check_matches_main_run() -> None:
    """Flag a design-check table whose main design picked other settings."""
    chosen = {"GLM": {"parameters": {"alpha": 1e-5, "n_knots": 5}}}
    table = pd.DataFrame(
        {
            "design": ["Main design", "Five folds"],
            "model": ["GLM", "GLM"],
            "parameters": [json.dumps({"alpha": 1e-5, "n_knots": 5}), "{}"],
        }
    )
    assert results_report.design_check_matches(table, chosen)
    table.loc[0, "parameters"] = json.dumps({"alpha": 1e-4, "n_knots": 5})
    assert not results_report.design_check_matches(table, chosen)


@pytest.mark.skipif(
    not (MODEL_RESULTS / "run_manifest.json").is_file(),
    reason="needs a completed `pixi run train`",
)
def test_results_notebook_runs(tmp_path: Path) -> None:
    """Execute the results notebook against the saved training results."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            str(NOTEBOOK),
            "--output-dir",
            str(tmp_path),
        ],
        check=True,
        env={
            **os.environ,
            "GRAVITY_REPORT_RESULTS": str(tmp_path / "figures"),
        },
        capture_output=True,
    )
    executed = json.loads((tmp_path / NOTEBOOK.name).read_text(encoding="utf-8"))
    errors = [
        output
        for cell in executed["cells"]
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]
    assert not errors
