"""Select model settings using only grouped training observations."""

import json
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from lightgbm import early_stopping
from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
)
from sklearn.pipeline import Pipeline

from gravity_trade.config import CONFIG, SEED
from gravity_trade.models import pipeline
from gravity_trade.preprocessing import GLM_FEATURES, LGBM_FEATURES

# Fit, early-stopping and outer-validation matrices and targets for one fold.
TreeFold = tuple[Any, pd.Series, Any, pd.Series, Any, pd.Series]


def estimator_grid(name: str = "GLM") -> dict[str, Any]:
    """Return Gaussian penalty settings and spline knots for the nonlinear GLM.

    Args:
        name: GLM, whose grid includes spline knots, or GLM-linear.

    Returns:
        Grid-search dimension names and candidate values.
    """
    settings = CONFIG["glm"]
    grid = {
        "estimator__alpha": settings["alpha"],
        "estimator__l1_ratio": settings["l1_ratio"],
    }
    if name == "GLM":
        grid["features__spline__basis__n_knots"] = settings["n_knots"]
    return grid


def tuning_sample(train: pd.DataFrame) -> pd.DataFrame:
    """Select complete training pairs with the experiment seed.

    Args:
        train: Prepared observations assigned to training.

    Returns:
        Complete records for the sampled training pairs.
    """
    fraction = CONFIG["tuning_fraction"]
    if fraction == 1:
        return train
    splitter = GroupShuffleSplit(n_splits=1, train_size=fraction, random_state=SEED)
    selected, _ = next(splitter.split(train, groups=train.pair_id))
    return train.iloc[selected]


def outward_step(key: str, edge: Any, neighbour: Any) -> Any:
    """Return the next value beyond a grid edge, or None when none exists.

    alpha and n_knots continue the grid's ratio between the edge and its
    neighbour, so 1e-5 after 1e-4 gives 1e-6 and 20 after 10 gives 40.
    n_knots stays at least 2, the fewest SplineTransformer accepts.
    l1_ratio is bounded by 0 (ridge) and 1 (lasso), so an edge below its
    limit steps to the limit and an edge at the limit has no next value.

    Args:
        key: Grid-search parameter name.
        edge: Winning value at the smallest or largest end of the grid.
        neighbour: The adjacent grid value on the inner side of the edge.

    Returns:
        The value one step outside the grid, or None.
    """
    if key.endswith("l1_ratio"):
        limit = 0.0 if edge < neighbour else 1.0
        return None if edge == limit else limit
    step = edge * edge / neighbour
    if key.endswith("n_knots"):
        step = max(2, round(step))
        return None if step == edge else step
    return step


def boundary_extension(
    best: dict[str, Any], grid: dict[str, list[Any]]
) -> list[dict[str, list[Any]]]:
    """Step one value outward for every winning setting on a grid edge.

    Settings inside the grid keep their winning value. When several settings
    sit on an edge, every combination of their winning and outward values is
    tried, so the extension can detect settings that move together.

    Args:
        best: Initial search winner with its estimator parameter names.
        grid: The initial search grid.

    Returns:
        Singleton grids for the untested combinations, or an empty list when
        no winning setting can move outward.
    """
    options: dict[str, list[Any]] = {}
    for key, values in grid.items():
        ordered = sorted(set(values))
        if len(ordered) < 2 or best[key] not in (ordered[0], ordered[-1]):
            continue
        neighbour = ordered[1] if best[key] == ordered[0] else ordered[-2]
        outward = outward_step(key, best[key], neighbour)
        if outward is not None:
            options[key] = [best[key], outward]
    winner = tuple(best[key] for key in options)
    return [
        {
            **{key: [value] for key, value in best.items()},
            **{key: [value] for key, value in zip(options, combination, strict=True)},
        }
        for combination in product(*options.values())
        if combination != winner
    ]


def gaussian_cv(
    base: Pipeline,
    grid: dict[str, Any] | list[dict[str, list[Any]]],
    sample: pd.DataFrame,
    cv: GroupKFold,
) -> pd.DataFrame:
    """Score Gaussian candidates on the same grouped training folds.

    Args:
        base: Unfitted model pipeline.
        grid: Candidate settings in GridSearchCV format.
        sample: Training observations used for tuning.
        cv: Deterministically seeded country-pair splitter.

    Returns:
        Per-candidate results, including all fold scores.
    """
    search = GridSearchCV(
        base,
        grid,
        cv=cv,
        scoring="neg_mean_squared_error",
        error_score="raise",
        refit=False,
    )
    search.fit(sample, sample.log_trade, groups=sample.pair_id)
    return pd.DataFrame(search.cv_results_)


def tune(
    name: str, train: pd.DataFrame, csv_path: Path
) -> tuple[Pipeline, dict[str, Any]]:
    """Select settings on sampled training pairs and refit on all training rows.

    Args:
        name: Model to tune: GLM, GLM-linear or LGBM.
        train: Prepared observations assigned to training.
        csv_path: Destination for the complete tuning trial table.

    Returns:
        Best pipeline refitted on full training data and its search metadata.
    """
    sample = tuning_sample(train)
    print(
        f"Tuning {name}: {len(sample):,} rows / {sample.pair_id.nunique():,} pairs",
        flush=True,
    )
    cv = GroupKFold(CONFIG["folds"], shuffle=True, random_state=SEED)
    if name in {"GLM", "GLM-linear"}:
        base = pipeline(name, GLM_FEATURES)
        grid = estimator_grid(name)
        scores = gaussian_cv(base, grid, sample, cv)
        scores["stage"] = "initial"
        initial = scores.loc[scores.mean_test_score.idxmax(), "params"]
        extension = boundary_extension(initial, grid)
        if extension:
            extra = gaussian_cv(base, extension, sample, cv)
            scores = pd.concat(
                [scores, extra.assign(stage="boundary_extension")], ignore_index=True
            )
        # Each GridSearchCV ranks its own candidates. Rank the combined table.
        scores["rank_test_score"] = scores.mean_test_score.rank(
            method="min", ascending=False
        ).astype(int)
        scores.to_csv(csv_path, index=False)
        winner = scores.loc[scores.mean_test_score.idxmax()]
        best_params = winner["params"]
        params = {
            key.removeprefix("estimator__").removeprefix(
                "features__spline__basis__"
            ): value
            for key, value in best_params.items()
        }
        fitted = base.set_params(**best_params).fit(train, train.log_trade)
        selection = {"parameters": params, "cv_mse": float(-winner["mean_test_score"])}
    else:
        fitted, selection = tune_trees(sample, csv_path, cv, train)
    selection.update(
        tuning_rows=len(sample),
        tuning_pairs=int(sample.pair_id.nunique()),
        refit_rows=len(train),
    )
    return fitted, selection


def trial_history(trials: pd.DataFrame) -> pd.DataFrame:
    """Return one readable row per Optuna trial with the running best score.

    Args:
        trials: Optuna trial table with fold metadata, as saved to cv_lgbm.csv.

    Returns:
        Trials in the order they ran, with the number of folds scored, the
        stopping iteration of each fold and the best complete score so far.
    """
    fold_mse = trials.user_attrs_fold_mse.map(json.loads)
    complete = trials.state.eq("COMPLETE")
    table = pd.DataFrame(
        {
            "trial": trials.number,
            "state": trials.state,
            "folds_scored": fold_mse.map(len),
            "cv_mse": trials.value,
            **{
                column.removeprefix("params_"): trials[column]
                for column in trials
                if column.startswith("params_")
            },
            "fold_iterations": trials.user_attrs_fold_iterations.map(json.loads),
            # Pruned trials score only some folds, so they never set the best.
            "best_so_far": trials.value.where(complete).cummin().ffill(),
        }
    )
    return table.sort_values("trial", ignore_index=True)


def prepare_tree_folds(
    train: pd.DataFrame, base: Pipeline, cv: GroupKFold
) -> list[TreeFold]:
    """Cache fold-local matrices for fitting, early stopping, and outer scoring.

    Args:
        train: Prepared observations assigned to training.
        base: An unfitted pipeline whose preprocessors and estimator can be cloned.
        cv: Group-aware splitter for the tuning sample.

    Returns:
        Transformed inner-fit, early-stop, and outer-score data for each fold.
    """
    settings = CONFIG["lgbm"]
    prepared_folds: list[TreeFold] = []
    for fit_ids, val_ids in cv.split(train, groups=train.pair_id):
        outer_train, validation = train.iloc[fit_ids], train.iloc[val_ids]
        inner = GroupShuffleSplit(
            n_splits=1, test_size=settings["stopping_size"], random_state=SEED
        )
        fit, stop = next(inner.split(outer_train, groups=outer_train.pair_id))
        inner_train, stopping = outer_train.iloc[fit], outer_train.iloc[stop]
        preprocessor = clone(base[:-1])
        x_fit = preprocessor.fit_transform(inner_train, inner_train.log_trade)
        prepared_folds.append(
            (
                x_fit,
                inner_train.log_trade,
                preprocessor.transform(stopping),
                stopping.log_trade,
                preprocessor.transform(validation),
                validation.log_trade,
            )
        )
    return prepared_folds


def tune_trees(
    train: pd.DataFrame, csv_path: Path, cv: GroupKFold, refit_data: pd.DataFrame
) -> tuple[Pipeline, dict[str, Any]]:
    """Select settings with Optuna, then refit at the median stopping round.

    Trials run sequentially so TPE and pruning see trials in a fixed order.
    Each fold runs early stopping on its inner validation set. Optuna can
    prune after observing outer validation scores, before starting another fold.

    Args:
        train: Prepared observations assigned to training.
        csv_path: Destination for the complete tuning trial table.
        cv: Group-aware splitter for the tuning sample.
        refit_data: Complete primary training frame for the selected estimator refit.

    Returns:
        Refitted LightGBM pipeline and the winning Optuna trial metadata.
    """
    settings = CONFIG["lgbm"]
    base = pipeline("LGBM", LGBM_FEATURES)
    folds = prepare_tree_folds(train, base, cv)
    sampler = optuna.samplers.TPESampler(seed=SEED)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=settings["pruning_startup_trials"],
        n_warmup_steps=0,
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)

    def objective(trial: optuna.Trial) -> float:
        """Score one sampled LightGBM setting by grouped cross-validation.

        Each fold stops early on its inner split and is scored on its outer
        validation pairs. The trial is pruned between folds when its running
        mean error is worse than the median that earlier trials reported after
        the same number of folds.

        Args:
            trial: Optuna trial receiving parameters, intermediate losses, and
                metadata.

        Returns:
            Mean log-trade MSE across all outer folds for an unpruned trial.
        """
        params = {
            "learning_rate": trial.suggest_float(
                "learning_rate", *settings["learning_rate"], log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", *settings["num_leaves"]),
            "min_child_weight": trial.suggest_float(
                "min_child_weight", *settings["min_child_weight"], log=True
            ),
        }

        def fit_fold(fold: TreeFold) -> tuple[float, int]:
            """Fit one fold and score its outer validation set.

            Args:
                fold: Prepared fit, stopping, and outer validation matrices.

            Returns:
                Outer log-trade MSE and the best boosting iteration.
            """
            x_fit, y_fit, x_stop, y_stop, x_val, y_val = fold
            model = clone(base[-1]).set_params(
                n_estimators=settings["max_estimators"], **params
            )
            callbacks: list[Any] = [
                early_stopping(
                    settings["stopping_rounds"],
                    min_delta=settings["stopping_min_delta"],
                    verbose=False,
                )
            ]
            model.fit(
                x_fit,
                y_fit,
                eval_X=x_stop,
                eval_y=y_stop,
                eval_metric="l2",
                callbacks=callbacks,
            )
            error = float(np.mean((model.predict(x_val) - y_val.to_numpy()) ** 2))
            return error, int(model.best_iteration_)

        errors, iterations = [], []
        for step, fold in enumerate(folds):
            error, best_iteration = fit_fold(fold)
            errors.append(error)
            iterations.append(best_iteration)
            mean_error = float(np.mean(errors))
            trial.report(mean_error, step=step)
            trial.set_user_attr("fold_mse", errors.copy())
            trial.set_user_attr("fold_iterations", iterations.copy())
            if step + 1 < len(folds) and trial.should_prune():
                raise optuna.TrialPruned(f"Pruned after {step + 1} folds")
        return mean_error

    study.optimize(objective, n_trials=settings["trials"], n_jobs=1)
    study.trials_dataframe(
        attrs=("number", "value", "params", "user_attrs", "state")
    ).to_csv(csv_path, index=False)
    winner = study.best_trial
    iterations = winner.user_attrs["fold_iterations"]
    best = {**winner.params, "n_estimators": int(np.median(iterations))}
    model = base.set_params(
        **{f"estimator__{key}": value for key, value in best.items()}
    )
    return model.fit(refit_data, refit_data.log_trade), {
        "parameters": best,
        "cv_mse": winner.value,
        "optuna_trial": winner.number,
        "early_stopping_fold_iterations": iterations,
        "iteration_cap": settings["max_estimators"],
        "completed_trials": sum(
            trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
        ),
        "attempted_trials": len(study.trials),
    }
