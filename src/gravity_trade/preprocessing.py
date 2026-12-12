"""Build the intensive-margin sample of positive bilateral exports."""

from pathlib import Path

import numpy as np
import pandas as pd

from gravity_trade.data import GEOGRAPHY, MACRO, POLICY, SIDES, load_data
from gravity_trade.feature_metadata import FEATURE_METADATA
from gravity_trade.paths import PREPARED, RESULTS

CORE = ["log_gdp_o_lag", "log_gdp_d_lag", "log_dist"]
LEGAL_ORIGINS = ["legal_new_o", "legal_new_d", "legal_old_o", "legal_old_d"]
LINKS = [*GEOGRAPHY, "time_gap", *LEGAL_ORIGINS]
POLICIES = POLICY
CONTEXT = ["year", "log_pop_o_lag", "log_pop_d_lag"]
FEATURES = CORE + LINKS + POLICIES + CONTEXT
CATEGORICAL = ["iso3_o", "iso3_d", *LEGAL_ORIGINS]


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
    data = data.loc[data.year.between(1996, 2020)].copy()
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

    The input includes 1995 for exact calendar lags. The returned audit counts rows after each filter. Country codes are kept for the pair key.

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
    columns = [
        "pair_id",
        "tradeflow_baci",
        "log_trade",
        "iso3_o",
        "iso3_d",
        *FEATURES,
    ]
    return data[columns], pd.Series(counts)


def feature_dictionary(data: pd.DataFrame) -> pd.DataFrame:
    """Describe every prepared variable in a data dictionary.

    Args:
        data: Prepared observations returned by clean.

    Returns:
        One metadata row per prepared variable.
    """
    names = list(data.columns)
    metadata = pd.DataFrame.from_dict(
        {name: FEATURE_METADATA[name] for name in names},
        orient="index",
        columns=["definition", "unit", "source_fields", "construction"],
    )
    metadata["dtype"] = data.dtypes.astype(str)
    metadata["missing_share"] = data.isna().mean()
    return metadata


def validate_prepared(data: pd.DataFrame) -> None:
    """Validate trade amounts, log targets and unique cross-border keys before saving.

    Args:
        data: Input observations in the format described above.

    Returns:
        None.
    """
    if data.empty or not np.isfinite(data[["log_trade", "tradeflow_baci"]]).all().all():
        raise ValueError("Prepared data must have finite trade targets.")
    if not data.tradeflow_baci.gt(0).all() or not data.year.between(1996, 2020).all():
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


def save_prepared(
    data: pd.DataFrame,
    audit: pd.Series,
    path: Path = PREPARED,
    results: Path = RESULTS,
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
