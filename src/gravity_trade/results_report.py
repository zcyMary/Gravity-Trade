"""Tidy the saved training results for the results notebook.

The notebook reads the files that ``pixi run train`` writes to ``results/model_results/``.
These helpers turn the raw search tables into readable ones, locate each
selected LightGBM setting inside its search range and check whether an
optional design-check table belongs to the current run.
"""

import json
import math
from typing import Any

import numpy as np
import pandas as pd

# GridSearchCV column names and their readable GLM setting names.
GLM_SETTINGS = {
    "param_estimator__alpha": "alpha",
    "param_estimator__l1_ratio": "l1_ratio",
    "param_features__spline__basis__n_knots": "n_knots",
}
# LightGBM settings that Optuna samples on a log scale.
LOG_SCALE = {"learning_rate", "min_child_weight"}


def glm_search(cv: pd.DataFrame) -> pd.DataFrame:
    """Return one readable row per GLM candidate in both tuning rounds.

    Args:
        cv: GridSearchCV results with a ``stage`` column, as saved by tuning.

    Returns:
        Candidates ordered by round and then by cross-validated MSE, with the
        MSE of every fold and a flag for the overall winner.
    """
    settings = [column for column in GLM_SETTINGS if column in cv]
    folds = sorted(
        (column for column in cv if column.startswith("split")),
        key=lambda column: int(column.removeprefix("split").split("_")[0]),
    )
    table = pd.DataFrame(
        {
            "round": cv.stage.map({"initial": 1, "boundary_extension": 2}),
            **{GLM_SETTINGS[column]: cv[column] for column in settings},
            **{f"fold_{i + 1}_mse": -cv[column] for i, column in enumerate(folds)},
            "cv_mse": -cv.mean_test_score,
            "selected": cv.rank_test_score.eq(1),
        }
    )
    return table.sort_values(["round", "cv_mse"], ignore_index=True)


def optuna_search(cv: pd.DataFrame) -> pd.DataFrame:
    """Return one readable row per Optuna trial with the running best score.

    Args:
        cv: Optuna trial table with fold metadata, as saved by tuning.

    Returns:
        Trials in the order they ran, with the number of folds scored, the
        stopping iteration of each fold and the best complete score so far.
    """
    fold_mse = cv.user_attrs_fold_mse.map(json.loads)
    complete = cv.state.eq("COMPLETE")
    table = pd.DataFrame(
        {
            "trial": cv.number,
            "state": cv.state,
            "folds_scored": fold_mse.map(len),
            "cv_mse": cv.value,
            **{
                column.removeprefix("params_"): cv[column]
                for column in cv
                if column.startswith("params_")
            },
            "fold_iterations": cv.user_attrs_fold_iterations.map(json.loads),
            "best_so_far": cv.value.where(complete).cummin().ffill(),
        }
    )
    return table.sort_values("trial", ignore_index=True)


def search_position(value: float, lower: float, upper: float, log: bool) -> float:
    """Locate a value within a search range, from 0 at the lower bound to 1.

    Args:
        value: Selected setting.
        lower: Lower bound of the search range.
        upper: Upper bound of the search range.
        log: Whether the range was searched on a log scale.

    Returns:
        Relative position of the value within the range.
    """
    if log:
        value, lower, upper = math.log(value), math.log(lower), math.log(upper)
    return (value - lower) / (upper - lower)


def lgbm_positions(
    parameters: dict[str, Any], settings: dict[str, Any]
) -> pd.DataFrame:
    """Show where each selected LightGBM setting lies within its range.

    Args:
        parameters: Selected LightGBM parameters, including ``n_estimators``.
        settings: The ``lgbm`` section of the configuration used for the run.

    Returns:
        One row per searched setting and one for the number of trees, with
        the range, the selected value and its relative position.
    """
    rows = [
        {
            "setting": name,
            "lower": settings[name][0],
            "upper": settings[name][1],
            "selected": value,
            "scale": "log" if name in LOG_SCALE else "linear",
            "position": search_position(
                value, settings[name][0], settings[name][1], name in LOG_SCALE
            ),
        }
        for name, value in parameters.items()
        if name != "n_estimators"
    ]
    rows.append(
        {
            "setting": "n_estimators",
            "lower": 1,
            "upper": settings["max_estimators"],
            "selected": parameters["n_estimators"],
            "scale": "linear",
            "position": parameters["n_estimators"] / settings["max_estimators"],
        }
    )
    return pd.DataFrame(rows).set_index("setting")


def grouped_errors(table: pd.DataFrame) -> pd.DataFrame:
    """Flatten a grouped error table into one MSE column per model.

    Args:
        table: Error table read with a two-level header of model and statistic.

    Returns:
        The group size, each model's MSE and the GLM minus LightGBM gap.
    """
    flat = pd.DataFrame(
        {
            "rows": table[("GLM_sqerr", "size")].astype(int),
            "GLM_mse": table[("GLM_sqerr", "mean")].astype(float),
            "LGBM_mse": table[("LGBM_sqerr", "mean")].astype(float),
        }
    )
    flat["gap"] = flat.GLM_mse - flat.LGBM_mse
    # Interval labels such as "(8.081, 8.655]" sort as text; order by left edge.
    edges = flat.index.to_frame().map(_left_edge)
    return flat.iloc[np.lexsort([edges[c] for c in reversed(edges.columns)])]


def _left_edge(label: object) -> float:
    """Return the numeric left edge of an interval label, or the number itself.

    Args:
        label: A group label such as a year or ``"(8.081, 8.655]"``.

    Returns:
        The value used to order the groups.
    """
    text = str(label)
    return float(text.strip("([").split(",")[0]) if text[:1] in "([" else float(text)


def design_check_matches(table: pd.DataFrame, chosen: dict[str, Any]) -> bool:
    """Check that a design-check table was produced with the current settings.

    The main design is tuned again inside the design check. Its selected
    parameters equal those of the main run only if both used the same code,
    configuration and data.

    Args:
        table: The saved design-check table.
        chosen: The ``chosen`` section of ``results/model_results/design.json``.

    Returns:
        Whether every model's main-design parameters match the main run.
    """
    main = table.loc[table.design.eq("Main design")].set_index("model")
    if set(main.index) != set(chosen):
        return False
    return all(
        json.loads(main.loc[name, "parameters"]).keys()
        == chosen[name]["parameters"].keys()
        and np.allclose(
            list(json.loads(main.loc[name, "parameters"]).values()),
            list(chosen[name]["parameters"].values()),
        )
        for name in chosen
    )
