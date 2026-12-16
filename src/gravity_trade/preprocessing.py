"""Build the intensive-margin sample and an auditable feature allowlist."""

from pathlib import Path

import numpy as np
import pandas as pd

from gravity_trade.data import (
    FIRST_YEAR,
    GEOGRAPHY,
    LAST_YEAR,
    MACRO,
    POLICY,
    SIDES,
    load_data,
)
from gravity_trade.feature_metadata import FEATURE_METADATA
from gravity_trade.paths import MODEL_RESULTS, PREPARED

# Modelled trade years: the first extracted year only supplies lagged values.
TARGET_YEARS = (FIRST_YEAR + 1, LAST_YEAR)
CORE = ["log_gdp_o_lag", "log_gdp_d_lag", "log_dist"]
LEGAL_ORIGINS = ["legal_new_o", "legal_new_d", "legal_old_o", "legal_old_d"]
LINKS = [*GEOGRAPHY, "time_gap", *LEGAL_ORIGINS]
POLICIES = POLICY
MULTILATERAL = ["remoteness_o", "remoteness_d"]
CONTEXT = ["year", "log_pop_o_lag", "log_pop_d_lag"]
FEATURES = CORE + LINKS + POLICIES + CONTEXT
COUNTRY_EFFECTS = ["iso3_o", "iso3_d"]
LGBM_FEATURES = FEATURES + MULTILATERAL
GLM_FEATURES = FEATURES + COUNTRY_EFFECTS
CATEGORICAL = [*COUNTRY_EFFECTS, *LEGAL_ORIGINS]


def lagged_links(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return positive target-year flows with lagged size measures attached.

    Lags are joined by country ID and the exact previous calendar year. Rows
    without positive lagged GDP are kept here so that they can be inspected;
    clean removes them.

    Args:
        raw: Raw CEPII country-pair-year records, including 1995.

    Returns:
        Positive flows with log lagged GDP and population, and row counts after
        each filter.
    """
    counts = {"years_1995_2020": len(raw)}
    data = raw.loc[
        raw.country_exists_o.eq(1)
        & raw.country_exists_d.eq(1)
        & raw.iso3_o.notna()
        & raw.iso3_d.notna()
        & raw.iso3_o.ne(raw.iso3_d)
    ].copy()
    counts["existing_cross_border"] = len(data)
    macro = pd.concat(
        [
            data[[f"country_id_{side}", "year", *[f"{m}_{side}" for m in MACRO]]]
            .rename(
                columns={
                    f"country_id_{side}": "country_id",
                    **{f"{m}_{side}": m for m in MACRO},
                }
            )
            .drop_duplicates()
            for side in SIDES
        ]
    ).drop_duplicates()
    macro = macro.groupby(["country_id", "year"], as_index=False)[list(MACRO)].median()
    macro["year"] += 1
    data = data.loc[data.year.between(*TARGET_YEARS)].copy()
    counts["target_years"] = len(data)
    data = data.loc[data.tradeflow_baci.gt(0)].copy()
    counts["positive_baci"] = len(data)
    for side in SIDES:
        lag = macro.rename(
            columns={
                "country_id": f"country_id_{side}",
                **{m: f"{m}_{side}_lag" for m in MACRO},
            }
        )
        data = data.merge(
            lag, on=[f"country_id_{side}", "year"], how="left", validate="many_to_one"
        )
        for name in ("gdp", "pop"):
            values = data[f"{name}_{side}_lag"]
            data[f"log_{name}_{side}_lag"] = np.log(values.where(values.gt(0)))
    return data, counts


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean the raw CEPII frame and return modelling rows plus row counts.

    The input includes 1995 for exact calendar lags. The returned audit counts
    rows after each filter. Country codes remain available for the pair key,
    fold-local remoteness and the GLM country fixed effects.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        Prepared model rows and sequential sample counts.
    """
    data, counts = lagged_links(raw)
    data = data.dropna(subset=CORE[:2]).copy()
    counts["positive_lagged_gdp"] = len(data)
    data["log_dist"] = np.log(data.dist.where(data.dist.gt(0)))
    data["log_trade"] = np.log(data.tradeflow_baci)
    data["time_gap"] = (data.gmt_offset_2020_o - data.gmt_offset_2020_d).abs()
    origin, dest = data.iso3_o.astype(str), data.iso3_d.astype(str)
    data["pair_id"] = (
        origin.where(origin.lt(dest), dest) + "|" + dest.where(origin.lt(dest), origin)
    )
    for category in CATEGORICAL:
        data[category] = data[category].astype("string").fillna("unknown").astype(str)
    validate_features(FEATURES)
    columns = ["pair_id", "tradeflow_baci", "log_trade", "iso3_o", "iso3_d", *FEATURES]
    return data[columns], pd.Series(counts)


def validate_features(features: list[str], *, model_name: str | None = None) -> None:
    """Raise when model inputs fall outside the prediction feature allowlist.

    Args:
        features: Names of the predictors a model asks for.
        model_name: Pipeline requesting the features, if known. The GLMs use
            country fixed effects in place of remoteness.

    Returns:
        None.
    """
    allowed = GLM_FEATURES if model_name in {"GLM", "GLM-linear"} else LGBM_FEATURES
    leaked = {
        name
        for name in features
        if name in {"pair_id", "log_trade", "scaled_sci_2021"}
        or name.startswith(("tradeflow", "manuf_", "gdp_source", "country_"))
    }
    forbidden = leaked | (set(features) - set(allowed))
    if forbidden:
        raise ValueError(f"Unexpected or leaking predictors: {sorted(forbidden)}")


def prediction_inputs(data: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Check new rows for a saved pipeline and keep only the columns it reads.

    LightGBM reads the country codes to rebuild remoteness, which it then uses
    in place of the country effects. Every other column, such as the target or
    raw trade values, is dropped. Missing optional indicators may stay missing:
    the pipelines impute them.

    Args:
        data: Rows to predict, with the prepared column names and types.
        model_name: Saved pipeline to predict with: GLM or LGBM.

    Returns:
        The required columns of data, in a fixed order.
    """
    inputs = {"GLM": GLM_FEATURES, "LGBM": [*FEATURES, *COUNTRY_EFFECTS]}
    if model_name not in inputs:
        raise ValueError(f"Unknown saved model: {model_name}. Use GLM or LGBM.")
    required = inputs[model_name]
    missing = [name for name in required if name not in data]
    if missing:
        raise ValueError(f"{model_name} prediction needs columns: {missing}")
    rows = data[required]
    text = [name for name in required if name in CATEGORICAL]
    numbers = [name for name in required if name not in CATEGORICAL]
    wrong = [
        name
        for name in text
        if not (
            pd.api.types.is_string_dtype(rows[name])
            or isinstance(rows[name].dtype, pd.CategoricalDtype)
        )
    ] + [name for name in numbers if not pd.api.types.is_numeric_dtype(rows[name])]
    if not pd.api.types.is_integer_dtype(rows.year):
        wrong.append("year")
    if wrong:
        raise ValueError(f"Columns with the wrong type: {sorted(set(wrong))}")
    infinite = [name for name in numbers if np.isinf(rows[name]).any()]
    if infinite:
        raise ValueError(f"Columns with infinite values: {infinite}")
    empty = [
        name for name in [*CORE, "year", *COUNTRY_EFFECTS] if rows[name].isna().any()
    ]
    if empty:
        raise ValueError(f"Columns that must not be missing: {empty}")
    return rows


def feature_dictionary(data: pd.DataFrame) -> pd.DataFrame:
    """Describe prepared variables and train-fitted inputs in a data dictionary.

    Args:
        data: Prepared observations returned by clean.

    Returns:
        One metadata row per prepared variable or fold-derived feature.
    """
    names = [*data.columns, *(name for name in MULTILATERAL if name not in data)]
    metadata = pd.DataFrame.from_dict(
        {name: FEATURE_METADATA[name] for name in names},
        orient="index",
        columns=["definition", "unit", "source_fields", "construction"],
    )
    metadata["dtype"] = data.dtypes.astype(str).reindex(names, fill_value="float64")
    metadata["missing_share"] = data.isna().mean().reindex(names)
    metadata["stage"] = [
        "training fold" if name in MULTILATERAL else "prepared" for name in names
    ]
    return metadata


def validate_prepared(data: pd.DataFrame) -> None:
    """Validate trade amounts, log targets and unique cross-border keys before saving.

    Args:
        data: Prepared observations returned by clean.

    Returns:
        None.
    """
    if data.empty or not np.isfinite(data[["log_trade", "tradeflow_baci"]]).all().all():
        raise ValueError("Prepared data must have finite trade targets.")
    if (
        not data.tradeflow_baci.gt(0).all()
        or not data.year.between(*TARGET_YEARS).all()
    ):
        raise ValueError("Invalid prepared trade amount or year.")
    if not np.allclose(
        data.log_trade, np.log(data.tradeflow_baci), rtol=1e-7, atol=1e-8
    ):
        raise ValueError("Prepared log_trade must equal log(tradeflow_baci).")
    if (
        data[["iso3_o", "iso3_d", "pair_id"]].isna().any().any()
        or data.iso3_o.eq(data.iso3_d).any()
    ):
        raise ValueError("Prepared observations must have cross-border identifiers.")
    if data.duplicated(["iso3_o", "iso3_d", "year"]).any():
        raise ValueError("Prepared data contain duplicate directed country-pair years.")
    origins, destinations = data.iso3_o, data.iso3_d
    forward = origins.lt(destinations)
    keys = (
        origins.where(forward, destinations)
        + "|"
        + destinations.where(forward, origins)
    )
    if not data.pair_id.eq(keys).all():
        raise ValueError("Prepared pair_id does not match the two endpoint codes.")


def validate_training_data(data: pd.DataFrame) -> None:
    """Check prepared data before training against the current configuration.

    The prepared file is written by prepare, so it can be older than
    config.yaml. Training stops if the file breaks the prepared-data checks
    or if its trade years differ from the configured target years.

    Args:
        data: Prepared observations read from data/gravity.parquet.

    Returns:
        None.
    """
    validate_prepared(data)
    covered = (int(data.year.min()), int(data.year.max()))
    if covered != TARGET_YEARS:
        raise ValueError(
            f"Prepared data cover {covered[0]}-{covered[1]}, but config.yaml asks "
            f"for {TARGET_YEARS[0]}-{TARGET_YEARS[1]}. "
            "Run `pixi run --locked prepare` again."
        )


def save_prepared(
    data: pd.DataFrame,
    audit: pd.Series,
    path: Path = PREPARED,
    results: Path = MODEL_RESULTS,
) -> Path:
    """Validate and write the prepared Parquet, cleaning audit and manifest.

    Both the prepare command and the EDA notebook call this function, so they
    write the same file.

    Args:
        data: Prepared observations returned by clean.
        audit: Sequential row counts returned by clean.
        path: Destination Parquet file.
        results: Directory for the audit and feature manifest.

    Returns:
        Path of the written Parquet file.
    """
    validate_prepared(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    data.to_parquet(path, index=False)
    audit.rename("rows").to_csv(results / "cleaning.csv")
    feature_dictionary(data).to_csv(results / "features.csv")
    return path


def main() -> None:
    """Write the Parquet, cleaning audit and feature manifest.

    Args:
        None.

    Returns:
        None.
    """
    data, audit = clean(load_data())
    save_prepared(data, audit)
    print(audit.to_string())


if __name__ == "__main__":
    main()
