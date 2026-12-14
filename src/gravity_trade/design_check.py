"""Check whether the tuning design drives the GLM and LightGBM comparison.

The main run tunes on a sample of training pairs with a fixed number of folds
and a fixed LightGBM trial budget.
This optional check repeats tuning, refitting and holdout scoring under the
alternative designs listed in config.yaml and writes one comparison table.
It never changes the main results, and it restores the configuration after
each design, including when a run fails.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import pandas as pd

from gravity_trade.config import CONFIG
from gravity_trade.evaluation import score
from gravity_trade.model_training import MODELS, split_pairs
from gravity_trade.paths import MODEL_RESULTS, PREPARED
from gravity_trade.tuning import tune

# Each design setting and the configuration section that holds it.
SETTINGS = {
    "folds": (),
    "tuning_fraction": (),
    "stopping_size": ("lgbm",),
    "trials": ("lgbm",),
}


def _section(path: tuple[str, ...]) -> dict[str, Any]:
    """Return the configuration mapping at the given path.

    Args:
        path: Keys leading from the top-level configuration to the section.

    Returns:
        The configuration mapping that holds the setting.
    """
    section = CONFIG
    for key in path:
        section = section[key]
    return section


def design_values() -> dict[str, Any]:
    """Return the design settings currently in force.

    Args:
        None.

    Returns:
        The number of folds, tuning fraction, early-stopping share and
        LightGBM trial budget.
    """
    return {name: _section(path)[name] for name, path in SETTINGS.items()}


@contextmanager
def applied(design: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Apply one design's settings and restore the configuration afterwards.

    Args:
        design: A design entry with a name and any settings it changes.

    Yields:
        The design settings in force while the block runs.
    """
    unknown = set(design) - {"name", *SETTINGS}
    if unknown:
        raise ValueError(f"Unknown design settings: {sorted(unknown)}")
    saved = design_values()
    try:
        for name, value in design.items():
            if name in SETTINGS and value is not None:
                _section(SETTINGS[name])[name] = value
        yield design_values()
    finally:
        # Restore in place: other modules may hold the nested mappings.
        for name, value in saved.items():
            _section(SETTINGS[name])[name] = value


def design_sensitivity(
    train: pd.DataFrame, test: pd.DataFrame, designs: list[dict[str, Any]]
) -> pd.DataFrame:
    """Tune, refit and score both primary models under each design.

    The main design from config.yaml always comes first, so the table can be
    read on its own.

    Args:
        train: Prepared observations assigned to training.
        test: Prepared observations assigned to the evaluation partition.
        designs: Alternative designs, each with a name and changed settings.

    Returns:
        One row per design and model with the selected settings, the
        cross-validation MSE and the holdout scores.
    """
    rows = []
    with TemporaryDirectory() as scratch:
        for design in [{"name": "Main design"}, *designs]:
            with applied(design) as values:
                for name in MODELS:
                    start = perf_counter()
                    model, selection = tune(
                        name, train, Path(scratch) / f"cv_{name.lower()}.csv"
                    )
                    rows.append(
                        {
                            "design": design["name"],
                            "model": name,
                            **values,
                            "tuning_pairs": selection["tuning_pairs"],
                            "parameters": json.dumps(selection["parameters"]),
                            "fold_iterations": json.dumps(
                                selection.get("early_stopping_fold_iterations")
                            ),
                            "cv_mse": selection["cv_mse"],
                            **score(test.log_trade, model.predict(test)),
                            "seconds": perf_counter() - start,
                        }
                    )
    return pd.DataFrame(rows)


def main() -> None:
    """Run the configured design check and save results/model_results/design_sensitivity.csv.

    Args:
        None.

    Returns:
        None.
    """
    data = pd.read_parquet(PREPARED)
    train, test = split_pairs(data)
    table = design_sensitivity(train, test, CONFIG["design_check"])
    MODEL_RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(MODEL_RESULTS / "design_sensitivity.csv", index=False)
    print(
        table[["design", "model", "cv_mse", "r2", "mse", "seconds"]].to_string(
            index=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
