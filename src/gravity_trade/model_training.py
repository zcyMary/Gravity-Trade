"""Train and evaluate the predeclared gravity experiment."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from hashlib import file_digest, md5
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from gravity_trade.config import CONFIG, SEED
from gravity_trade.evaluation import diagnostics, score
from gravity_trade.model_checks import (
    DALEX_ROWS,
    interaction_strength,
    learning_curve,
    validate_dalex_pdp,
)
from gravity_trade.models import pipeline
from gravity_trade.paths import MODEL_RESULTS, PREPARED, ROOT
from gravity_trade.plotting import plot_search_history
from gravity_trade.preprocessing import (
    CATEGORICAL,
    CONTEXT,
    CORE,
    GLM_FEATURES,
    LGBM_FEATURES,
    LINKS,
    POLICIES,
    validate_training_data,
)
from gravity_trade.tuning import trial_history, tune, tuning_sample

MODELS = ("GLM", "LGBM")


def split_pairs(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split directed observations by undirected pair, then check disjointness.

    Args:
        data: Prepared directed observations with a pair_id column.

    Returns:
        Training and holdout frames with disjoint undirected pair IDs.
    """
    threshold = int(CONFIG["test_size"] * (1 << 128))
    unique = data.pair_id.unique()
    held_out = {
        pair: int.from_bytes(
            md5(f"{SEED}:{pair}".encode(), usedforsecurity=False).digest(), "big"
        )
        < threshold
        for pair in unique
    }
    is_test = data.pair_id.map(held_out)
    train, test = data.loc[~is_test], data.loc[is_test]
    if not set(train.pair_id).isdisjoint(test.pair_id):
        raise RuntimeError("Undirected pair leakage across the holdout.")
    return train, test


def baselines(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predict test records using the training mean, year means, and core OLS.

    Args:
        train: Prepared observations assigned to training.
        test: Prepared observations assigned to the evaluation partition.

    Returns:
        Predictions from the constant mean, year mean, and core OLS.
    """
    y = train.log_trade
    return {
        "Training mean": np.repeat(y.mean(), len(test)),
        "Year mean": test.year.map(train.groupby("year").log_trade.mean())
        .fillna(y.mean())
        .to_numpy(),
        "Core OLS": pipeline("OLS", CORE).fit(train, y).predict(test),
    }


def fit_primary(
    train: pd.DataFrame, out: Path
) -> tuple[dict[str, Pipeline], dict[str, Any]]:
    """Run the primary searches and persist fitted pipelines and CV results.

    Args:
        train: Prepared observations assigned to training.
        out: Destination directory for generated tables or figures.

    Returns:
        Fitted primary pipelines and their tuning selections.
    """
    fitted, chosen = {}, {}
    for name in MODELS:
        start = perf_counter()
        fitted[name], chosen[name] = tune(name, train, out / f"cv_{name.lower()}.csv")
        elapsed = perf_counter() - start
        print(f"{name} tuning and full refit: {elapsed:.1f} seconds", flush=True)
        joblib.dump(fitted[name], out / f"{name.lower()}.joblib", compress=3)
    return fitted, chosen


def feature_ladder(
    name: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    params: dict[str, Any],
    final: np.ndarray,
) -> list[dict[str, Any]]:
    """Compare nested feature sets on a fixed holdout and fixed hyperparameters.

    Args:
        name: Model to refit for each feature block: GLM or LGBM.
        train: Prepared observations assigned to training.
        test: Prepared observations assigned to the evaluation partition.
        params: Selected hyperparameters for the final estimator.
        final: Predictions from the already fitted full-data primary pipeline.

    Returns:
        One evaluation record per feature block and the reused final fit.
    """
    blocks = (
        ("Core gravity", CORE),
        ("+ Geography and history", CORE + LINKS),
        ("+ Policy and political distance", CORE + LINKS + POLICIES),
        ("+ Year and lagged population", CORE + LINKS + POLICIES + CONTEXT),
    )
    sample = tuning_sample(train)
    workers = min(len(blocks), CONFIG["lgbm"]["threads"]) if name == "LGBM" else 1

    def fit_block(block: tuple[str, list[str]]) -> dict[str, Any]:
        """Fit the model on one feature block and score it on the holdout.

        The model is fitted on the tuning sample with the selected settings.

        Args:
            block: Feature block label and ordered predictor names.

        Returns:
            Score and fit-scope metadata for one feature subset.
        """
        label, columns = block
        model = pipeline(name, columns, **params)
        if name == "LGBM":
            model.set_params(estimator__n_jobs=CONFIG["lgbm"]["threads"] // workers)
        pred = model.fit(sample, sample.log_trade).predict(test)
        return {
            "model": name,
            "features": label,
            "train_scope": f"{CONFIG['tuning_fraction']:.0%} tuning pairs",
            "train_rows": len(sample),
            "train_pairs": int(sample.pair_id.nunique()),
            **score(test.log_trade, pred),
        }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = list(executor.map(fit_block, blocks))
    return [
        *rows,
        {
            "model": name,
            "features": (
                "+ Exporter and importer fixed effects"
                if name == "GLM"
                else "+ Remoteness"
            ),
            "train_scope": "Full primary fit (reused)",
            "train_rows": len(train),
            "train_pairs": int(train.pair_id.nunique()),
            **score(test.log_trade, final),
        },
    ]


def split_sensitivity(
    data: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    chosen: dict[str, Any],
) -> list[dict[str, Any]]:
    """Refit fixed primary settings for future and random-row sensitivity.

    Args:
        data: All prepared observations, used for the random-row split.
        train: Prepared observations assigned to training.
        test: Prepared observations assigned to the evaluation partition.
        chosen: Hyperparameter selections indexed by estimator name.

    Returns:
        Score records for historical and random-row refits.
    """
    cutoff = CONFIG["future_start"]
    earlier, future = train.loc[train.year.lt(cutoff)], test.loc[test.year.ge(cutoff)]
    row_train, row_test = train_test_split(
        data, test_size=CONFIG["test_size"], random_state=SEED
    )
    rows = []
    for name in MODELS:
        features = GLM_FEATURES if name == "GLM" else LGBM_FEATURES
        temporal = pipeline(name, features, **chosen[name]["parameters"]).fit(
            earlier, earlier.log_trade
        )
        random_row = pipeline(name, features, **chosen[name]["parameters"]).fit(
            row_train, row_train.log_trade
        )
        for label, model, frame in (
            (
                "Future and unseen pairs (fixed primary hyperparameters)",
                temporal,
                future,
            ),
            ("Random rows (fixed hyperparameters, diagnostic)", random_row, row_test),
        ):
            rows.append(
                {
                    "model": name,
                    "split": label,
                    "n": len(frame),
                    **score(frame.log_trade, model.predict(frame)),
                }
            )
    return rows


def alternative_models(
    train: pd.DataFrame, test: pd.DataFrame, params: dict[str, Any], out: Path
) -> None:
    """Save constrained-tree and level-scale core Poisson comparisons.

    Args:
        train: Prepared observations assigned to training.
        test: Prepared observations assigned to the evaluation partition.
        params: Selected hyperparameters for the final estimator.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    numeric = [column for column in LGBM_FEATURES if column not in CATEGORICAL]
    sample = tuning_sample(train)
    sample_fields = {
        "train_scope": f"{CONFIG['tuning_fraction']:.0%} tuning pairs",
        "train_rows": len(sample),
        "train_pairs": int(sample.pair_id.nunique()),
    }

    def curve(constrained: bool) -> dict[str, Any]:
        """Fit LightGBM with or without monotone constraints and score it.

        The model is fitted on the tuning sample with numeric inputs only.

        Args:
            constrained: Whether to impose LightGBM's expected directional constraints.

        Returns:
            Score and fit-scope metadata for the specified monotonicity setting.
        """
        model = pipeline("LGBM", numeric, constrained=constrained, **params)
        model.set_params(estimator__n_jobs=CONFIG["lgbm"]["threads"] // workers)
        pred = model.fit(sample, sample.log_trade).predict(test)
        return {
            "constrained": constrained,
            **sample_fields,
            **score(test.log_trade, pred),
        }

    workers = min(2, CONFIG["lgbm"]["threads"])
    with ThreadPoolExecutor(max_workers=workers) as executor:
        monotonic = list(executor.map(curve, (False, True)))
    pd.DataFrame(monotonic).to_csv(out / "monotonic.csv", index=False)
    mean = sample.tradeflow_baci.mean()
    ppml = pipeline("PPML", CORE).fit(sample, sample.tradeflow_baci / mean)
    level_pred = ppml.predict(test) * mean
    actual = test.tradeflow_baci
    deviance = 2 * np.mean(actual * np.log(actual / level_pred) - actual + level_pred)
    pd.DataFrame(
        [
            {
                "model": "Core PPML",
                **sample_fields,
                **score(actual, level_pred),
                "poisson_deviance_thousand_usd": float(deviance),
            }
        ]
    ).to_csv(out / "ppml.csv", index=False)


def additive_pipeline(
    params: dict[str, Any], data: pd.DataFrame, features: list[str] = LGBM_FEATURES
) -> Pipeline:
    """Build a LightGBM pipeline whose trees each split on a single input.

    LightGBM's interaction constraints refer to transformed columns, whose
    number depends on the categories seen in the data, so the preprocessing
    is fitted once to count them.

    Args:
        params: Hyperparameters for the final estimator.
        data: Observations the pipeline will be fitted on.
        features: Predictors to include, in order.

    Returns:
        An unfitted pipeline with one interaction group per transformed column.
    """
    model = pipeline("LGBM", features, **params)
    columns = clone(model[:-1]).fit_transform(data, data.log_trade).shape[1]
    return model.set_params(
        estimator__interaction_constraints=[[column] for column in range(columns)]
    )


def additive_trees(
    train: pd.DataFrame, test: pd.DataFrame, params: dict[str, Any], out: Path
) -> None:
    """Save the held-out score of the selected LightGBM without interactions.

    The additive refit keeps every selected setting and the full training set.
    It is scored at the selected tree count and at the tuning cap, because
    single-feature trees may need more rounds to reach their best fit.

    Args:
        train: Prepared observations assigned to training.
        test: Prepared observations assigned to the evaluation partition.
        params: Selected hyperparameters for the final estimator.
        out: Destination directory for generated tables or figures.

    Returns:
        None.
    """
    cap = int(CONFIG["lgbm"]["max_estimators"])
    model = additive_pipeline({**params, "n_estimators": cap}, train)
    model.fit(train, train.log_trade)
    transformed = model[:-1].transform(test)
    rows = []
    for trees in (int(params["n_estimators"]), cap):
        prediction = model[-1].predict(transformed, num_iteration=trees)
        rows.append(
            {
                "model": "Additive LightGBM",
                "trees": trees,
                "train_rows": len(train),
                "train_pairs": int(train.pair_id.nunique()),
                **score(test.log_trade, prediction),
            }
        )
    pd.DataFrame(rows).to_csv(out / "additive.csv", index=False)


def source_revision(root: Path) -> tuple[str | None, bool | None]:
    """Read Git provenance or the revision embedded in an exported source package.

    Args:
        root: Project directory.

    Returns:
        Source revision and whether the Git working tree contained tracked edits.
    """
    if (root / ".git").exists():
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True
            ).strip()
            status = subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=root,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None, None
        return revision, bool(status.strip())
    exported = root / "SOURCE_REVISION"
    return (
        exported.read_text(encoding="utf-8").strip() if exported.is_file() else None
    ), None


def main() -> None:
    """Run primary, diagnostic and robustness evaluations from the prepared data.

    Args:
        None.

    Returns:
        None.
    """
    started = perf_counter()
    started_at = datetime.now(UTC)
    revision, dirty = source_revision(ROOT)
    with PREPARED.open("rb") as prepared:
        data_sha256 = file_digest(prepared, "sha256").hexdigest()
    MODEL_RESULTS.mkdir(parents=True, exist_ok=True)
    manifest = MODEL_RESULTS / "run_manifest.json"
    manifest.unlink(missing_ok=True)
    data = pd.read_parquet(PREPARED)
    validate_training_data(data)
    train, test = split_pairs(data)
    fitted, chosen = fit_primary(train, MODEL_RESULTS)
    trials = trial_history(pd.read_csv(MODEL_RESULTS / "cv_lgbm.csv"))
    plot_search_history(trials, MODEL_RESULTS)
    primary = {name: model.predict(test) for name, model in fitted.items()}
    linear, linear_choice = tune(
        "GLM-linear", train, MODEL_RESULTS / "cv_glm_linear.csv"
    )
    # Order rows from the simplest benchmark to the most flexible model.
    predictions = (
        baselines(train, test) | {"Linear GLM": linear.predict(test)} | primary
    )
    metrics = [
        {
            "model": name,
            **score(test.log_trade, pred, actual_levels=test.tradeflow_baci.to_numpy()),
        }
        for name, pred in predictions.items()
    ]
    pd.DataFrame(metrics).to_csv(MODEL_RESULTS / "metrics.csv", index=False)
    design = {
        "seed": SEED,
        "train_rows": len(train),
        "test_rows": len(test),
        "train_pairs": int(train.pair_id.nunique()),
        "test_pairs": int(test.pair_id.nunique()),
        "chosen": chosen,
        "linear_glm_comparison": linear_choice,
        "split_method": "MD5 seeded pair_id",
        "economies": int(pd.concat([data.iso3_o, data.iso3_d]).nunique()),
    }
    (MODEL_RESULTS / "design.json").write_text(
        json.dumps(design, indent=2) + "\n", encoding="utf-8"
    )
    phase = perf_counter()
    diagnostics(test, predictions, fitted, MODEL_RESULTS)
    print(f"Holdout diagnostics: {perf_counter() - phase:.1f} seconds", flush=True)
    phase = perf_counter()
    ladder = [
        row
        for name in MODELS
        for row in feature_ladder(
            name, train, test, chosen[name]["parameters"], predictions[name]
        )
    ]
    pd.DataFrame(ladder).to_csv(MODEL_RESULTS / "ladder.csv", index=False)
    print(f"Feature ladder: {perf_counter() - phase:.1f} seconds", flush=True)
    phase = perf_counter()
    pd.DataFrame(split_sensitivity(data, train, test, chosen)).to_csv(
        MODEL_RESULTS / "sensitivity.csv", index=False
    )
    print(
        f"Future and random-row refits: {perf_counter() - phase:.1f} seconds",
        flush=True,
    )
    phase = perf_counter()
    alternative_models(train, test, chosen["LGBM"]["parameters"], MODEL_RESULTS)
    print(f"Alternative models: {perf_counter() - phase:.1f} seconds", flush=True)
    phase = perf_counter()
    additive_trees(train, test, chosen["LGBM"]["parameters"], MODEL_RESULTS)
    print(f"Additive LightGBM: {perf_counter() - phase:.1f} seconds", flush=True)
    phase = perf_counter()
    learning_curve(train, chosen["LGBM"]["parameters"], MODEL_RESULTS)
    sample = test.sample(min(DALEX_ROWS, len(test)), random_state=SEED).reset_index(
        drop=True
    )
    tree = fitted["LGBM"]
    transformed = tree.named_steps["remoteness"].transform(sample)
    validate_dalex_pdp(tree[1:], transformed).to_csv(
        MODEL_RESULTS / "dalex_pdp.csv", index=False
    )
    interaction_strength(
        {name: fitted[name][1:] for name in MODELS}, transformed
    ).to_csv(MODEL_RESULTS / "interactions.csv", index=False)
    print(
        f"Learning curve, DALEX and interaction checks: "
        f"{perf_counter() - phase:.1f} seconds",
        flush=True,
    )
    elapsed = perf_counter() - started
    metadata = {
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
        "training_evaluation_seconds": elapsed,
        "source_revision": revision,
        "tracked_files_modified": dirty,
        "prepared_data_sha256": data_sha256,
        "config": CONFIG,
    }
    pending = manifest.with_suffix(".tmp")
    pending.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    pending.replace(manifest)
    print(f"Total training and evaluation: {elapsed:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
