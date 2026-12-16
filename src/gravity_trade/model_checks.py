"""Reference-style boosting and partial-dependence checks."""

import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import record_evaluation
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from gravity_trade.config import CONFIG, SEED
from gravity_trade.evaluation import dependence
from gravity_trade.models import pipeline
from gravity_trade.plotting import plot_learning_curve
from gravity_trade.preprocessing import LGBM_FEATURES
from gravity_trade.tuning import prepare_tree_folds, tuning_sample

# Patience values replayed on the recorded curve besides the configured one.
PATIENCE_CHECKS = (5, 10, 20, 50, 100)
# A stricter minimum improvement replayed alongside the configured one.
STRICT_MIN_DELTA = 0.002
# Test rows used to compare the project's PDP with DALEX.
DALEX_ROWS = 2000
# Test rows used for Friedman's H-statistic; the cost grows with their square.
INTERACTION_ROWS = 300
# Core gravity pairs whose interaction strength is reported.
INTERACTION_PAIRS = (
    ("log_dist", "log_gdp_o_lag"),
    ("log_dist", "log_gdp_d_lag"),
    ("log_gdp_o_lag", "log_gdp_d_lag"),
)


def stopping_point(loss: np.ndarray, patience: int, minimum: float) -> tuple[int, int]:
    """Apply LightGBM's improvement rule to a recorded validation loss trajectory.

    Args:
        loss: Loss in training order, starting at the first tree.
        patience: Maximum number of trees without a qualifying improvement.
        minimum: Strict minimum improvement over the last accepted best loss.

    Returns:
        One-based best and stopping iterations.
    """
    best_round = 1
    best_loss = float("inf")
    for step, current in enumerate(loss, start=1):
        if current < best_loss - minimum:
            best_round, best_loss = step, current
        if step - best_round >= patience:
            return best_round, step
    return best_round, len(loss)


def stopping_rules(loss: np.ndarray, patience: int, minimum: float) -> pd.DataFrame:
    """Replay early stopping on one loss trajectory under several rules.

    The configured patience is replayed with no minimum improvement, with
    STRICT_MIN_DELTA and with the configured minimum. Each value in PATIENCE_CHECKS is
    replayed with the configured minimum, so the table shows whether a longer
    patience would have chosen a different tree.

    Args:
        loss: Validation loss in training order, starting at the first tree.
        patience: Configured number of trees without improvement before stopping.
        minimum: Configured minimum improvement.

    Returns:
        One row per rule with the best and stopping iterations, the loss at the
        best tree, the lowest loss after the stop, and the gap to the lowest
        loss on the whole trajectory.
    """
    rules = {(patience, delta) for delta in (0.0, STRICT_MIN_DELTA, minimum)}
    rules |= {(rounds, minimum) for rounds in PATIENCE_CHECKS}
    rows = []
    for rounds, delta in sorted(rules):
        best, stop = stopping_point(loss, rounds, delta)
        rows.append(
            {
                "patience": rounds,
                "min_delta": delta,
                "best_iteration": best,
                "stopping_iteration": stop,
                "best_at_stop_mse": float(loss[best - 1]),
                "best_after_stop_mse": float(loss[stop:].min())
                if stop < len(loss)
                else float("nan"),
                "gap_to_curve_best": float(loss[best - 1] - loss.min()),
            }
        )
    return pd.DataFrame(rows)


def learning_curve(train: pd.DataFrame, parameters: dict[str, Any], out: Path) -> None:
    """Replay one inner split beyond both early-stopping thresholds.

    Args:
        train: Main training data, before grouped subsampling.
        parameters: Selected LightGBM parameters including the refit tree count.
        out: Folder receiving the diagnostic tables and figure.

    Returns:
        None.
    """
    subset = tuning_sample(train)
    settings = CONFIG["lgbm"]
    cv = GroupKFold(CONFIG["folds"], shuffle=True, random_state=SEED)
    base = pipeline("LGBM", LGBM_FEATURES)
    x, y, x_val, y_val, _, _ = prepare_tree_folds(subset, base, cv)[0]
    params = {
        name: value for name, value in parameters.items() if name != "n_estimators"
    }
    model = clone(base[-1]).set_params(
        n_estimators=settings["max_estimators"], **params
    )
    history: dict[str, Any] = {}
    model.fit(
        x,
        y,
        eval_X=(x, x_val),
        eval_y=(y, y_val),
        eval_names=["training", "validation"],
        eval_metric="l2",
        callbacks=[record_evaluation(history)],
    )
    trace = pd.DataFrame(
        {
            "iteration": np.arange(1, len(history["training"]["l2"]) + 1),
            "train_mse": history["training"]["l2"],
            "validation_mse": history["validation"]["l2"],
        }
    )
    patience = int(settings["stopping_rounds"])
    marks = stopping_rules(
        trace.validation_mse.to_numpy(),
        patience,
        float(settings["stopping_min_delta"]),
    )
    trace.to_csv(out / "learning_curve.csv", index=False)
    marks.to_csv(out / "learning_curve_stops.csv", index=False)
    plot_learning_curve(trace, marks.loc[marks.patience.eq(patience)], out)


def validate_dalex_pdp(
    model: Pipeline,
    sample: pd.DataFrame,
    feature: str = "log_dist",
) -> pd.DataFrame:
    """Compare hand-written and DALEX PDPs on exactly the same rows and grid.

    Args:
        model: Fitted prediction pipeline with remoteness already materialized.
        sample: Evaluation frame including log_trade and predictors.
        feature: Numeric feature whose response is checked.

    Returns:
        Matching grid points, predictions, and absolute differences.
    """
    # Import DALEX here, inside the filter, to silence its import-time warnings.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="pkg_resources is deprecated as an API",
            category=UserWarning,
            module=r"dalex\._global_checks",
        )
        warnings.filterwarnings(
            "ignore",
            message=r"invalid escape sequence '\\[.]'",
            category=SyntaxWarning,
            module=r"(dalex\._explainer\.helper|.*[\\/]dalex[\\/]_explainer[\\/]helper)$",
        )
        import dalex as dx

    cohort = sample.iloc[:DALEX_ROWS].reset_index(drop=True)
    observed = cohort.drop(columns="log_trade")
    manual = dependence(observed, {"LGBM": model}, [feature]).sort_values("value")
    explainer = dx.Explainer(
        model,
        data=observed,
        y=cohort.log_trade.to_numpy(),
        predict_function=lambda estimator, frame: estimator.predict(frame),
        model_type="regression",
        verbose=False,
    )
    # DALEX 1.7 emits this notice for custom grids even when variables is omitted.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Parameter .variable_splits. overrides .variables.",
            category=UserWarning,
            module=r"dalex\.predict_explanations\._ceteris_paribus\.checks",
        )
        profile = explainer.model_profile(
            type="partial",
            N=None,
            variable_splits={feature: manual.value.to_numpy()},
            verbose=False,
        ).result.sort_values("_x_")
    np.testing.assert_allclose(
        manual.value.to_numpy(), profile["_x_"].to_numpy(dtype=float)
    )
    result = pd.DataFrame(
        {
            "feature": feature,
            "value": manual.value.to_numpy(),
            "manual_pdp": manual["mean"].to_numpy(),
            "dalex_pdp": profile["_yhat_"].to_numpy(dtype=float),
        }
    )
    result["absolute_difference"] = (result.manual_pdp - result.dalex_pdp).abs()
    np.testing.assert_allclose(result.manual_pdp, result.dalex_pdp, rtol=0, atol=1e-9)
    return result


def centered_dependence(
    model: Pipeline, rows: pd.DataFrame, features: list[str]
) -> np.ndarray:
    """Return the centered partial dependence at each row's own feature values.

    Args:
        model: Fitted prediction pipeline.
        rows: Observations used both as evaluation points and as background.
        features: Predictors fixed jointly at each row's values.

    Returns:
        One centered partial dependence value per row.
    """
    count = len(rows)
    background = pd.concat([rows] * count, ignore_index=True)
    for feature in features:
        background[feature] = np.repeat(rows[feature].to_numpy(), count)
    dependence_values = model.predict(background).reshape(count, count).mean(axis=1)
    return dependence_values - dependence_values.mean()


def interaction_strength(
    models: dict[str, Pipeline],
    sample: pd.DataFrame,
    pairs: tuple[tuple[str, str], ...] = INTERACTION_PAIRS,
) -> pd.DataFrame:
    """Compute Friedman's pairwise H-squared statistic for each model.

    H-squared is the share of the joint partial dependence of two features
    that their separate partial dependences do not explain: zero for an
    additive model, larger for stronger interaction.

    Args:
        models: Fitted prediction pipelines indexed by estimator name.
        sample: Evaluation rows in the format the pipelines expect.
        pairs: Feature pairs to test.

    Returns:
        One H-squared value per model and feature pair.
    """
    rows = sample.iloc[:INTERACTION_ROWS].reset_index(drop=True)
    records = []
    for name, model in models.items():
        for first, second in pairs:
            joint = centered_dependence(model, rows, [first, second])
            separate = centered_dependence(model, rows, [first]) + centered_dependence(
                model, rows, [second]
            )
            records.append(
                {
                    "model": name,
                    "feature_1": first,
                    "feature_2": second,
                    "rows": len(rows),
                    "h_squared": float(
                        np.sum((joint - separate) ** 2) / np.sum(joint**2)
                    ),
                }
            )
    return pd.DataFrame(records)
