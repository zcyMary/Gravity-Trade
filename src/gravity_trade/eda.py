"""Exploratory tables from raw and prepared CEPII observations."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from gravity_trade.data import (
    BUSINESS_COLUMNS,
    COLUMNS,
    DISTANCE_COLUMNS,
    EDA_COLUMNS,
    GEOGRAPHY,
    MIRROR_COLUMNS,
    RELEASE,
    SIDES,
)
from gravity_trade.feature_metadata import FEATURE_METADATA
from gravity_trade.paths import RAW
from gravity_trade.preprocessing import FEATURES, lagged_links

MISSING_THRESHOLD = 90.0
BINARY = (
    *GEOGRAPHY,
    "fta_wto",
    *(f"{indicator}_{side}" for side in SIDES for indicator in ("gatt", "wto", "eu")),
)
CORRELATION_FEATURES = [
    "log_gdp_o_lag",
    "log_pop_o_lag",
    "log_gdp_d_lag",
    "log_pop_d_lag",
    "log_dist",
    "remoteness_o",
    "remoteness_d",
]
TARGET_FEATURES = [
    *CORRELATION_FEATURES,
    "time_gap",
    "comrelig",
    "diplo_disagreement",
]


def active_links(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep cross-border observations between existing economies in target years.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        Raw observations restricted to existing cross-border country pairs.
    """
    return raw.loc[
        raw.year.between(1996, 2020)
        & raw.country_exists_o.eq(1)
        & raw.country_exists_d.eq(1)
        & raw.iso3_o.notna()
        & raw.iso3_d.notna()
        & raw.iso3_o.ne(raw.iso3_d)
    ]


def coverage_by_year(raw: pd.DataFrame) -> pd.DataFrame:
    """Return raw percent missing by year among active cross-border links.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        Missingness percentages with variables in rows and trade years in columns.
    """
    cols = [
        "tradeflow_baci",
        "gdp_o",
        "diplo_disagreement",
        "comrelig",
        *BUSINESS_COLUMNS,
    ]
    active = active_links(raw)
    return active[cols].isna().groupby(active.year).mean().mul(100).T


def reciprocal_trade(data: pd.DataFrame) -> pd.DataFrame:
    """Return one pair-year with both trade directions observed per row.

    A is the alphabetically first ISO code. Duplicate direction-year rows, if
    present, are averaged on the log scale before requiring both directions.

    Args:
        data: Input observations in the format described above.

    Returns:
        Pair-year log trade in both directions.
    """
    direction = np.where(data.iso3_o.lt(data.iso3_d), "a_to_b", "b_to_a")
    pairs = data.assign(direction=direction).pivot_table(
        index=["pair_id", "year"],
        columns="direction",
        values="log_trade",
        aggfunc="mean",
    )
    return pairs.reindex(columns=["a_to_b", "b_to_a"]).dropna()


def mirror_trade(raw: pd.DataFrame) -> pd.DataFrame:
    """Return log-positive BACI and contemporary Comtrade and IMF declarations.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        Observed BACI, Comtrade and IMF values transformed to logs.
    """
    trades = active_links(raw)[["tradeflow_baci", *MIRROR_COLUMNS]]
    return np.log(trades.where(trades.gt(0))).dropna(subset=["tradeflow_baci"])


def category_effects(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize observed log-trade contrasts and their sample sizes by group.

    Args:
        data: Input observations in the format described above.

    Returns:
        Binary contrasts sorted from lowest to highest.
    """
    binary = []
    for name in (feature for feature in BINARY if feature in data):
        if not data[name].dropna().isin([0, 1]).all():
            continue
        groups = data.groupby(name).log_trade.agg(["size", "mean"])
        if len(groups) == 2:
            binary.append(
                {
                    "feature": name,
                    "contrast": groups.at[1, "mean"] - groups.at[0, "mean"],
                    "n_yes": groups.at[1, "size"],
                    "n_no": groups.at[0, "size"],
                }
            )
    return pd.DataFrame(binary).sort_values("contrast")


def conditioned_distance(train: pd.DataFrame) -> pd.DataFrame:
    """Summarize the training distance relationship by GDP-product tertile.

    Args:
        train: Training rows with log distance, lagged GDP, and log trade.

    Returns:
        Pooled and within-tertile means on a common training distance grid.
    """
    rows = (
        train[["log_dist", "log_trade", "log_gdp_o_lag", "log_gdp_d_lag"]]
        .dropna()
        .copy()
    )
    rows["bin"] = pd.qcut(rows.log_dist, 25, labels=False, duplicates="drop")
    rows["gdp_group"] = pd.qcut(
        rows.log_gdp_o_lag + rows.log_gdp_d_lag,
        3,
        labels=["Low GDP product", "Middle GDP product", "High GDP product"],
    )
    centers = np.exp(rows.groupby("bin").log_dist.mean())
    grouped = (
        rows.groupby(["bin", "gdp_group"], observed=True)
        .log_trade.agg(["mean", "size"])
        .reset_index()
    )
    overall = (
        rows.groupby("bin")
        .log_trade.agg(["mean", "size"])
        .reset_index()
        .assign(gdp_group="Pooled")
    )
    result = pd.concat([overall, grouped], ignore_index=True)
    result["distance_km"] = result.bin.map(centers)
    return result


def annual_composition(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize row counts, pair counts and trade for each sample year.

    Args:
        data: Cleaned positive-trade observations with undirected pair IDs.

    Returns:
        Annual counts and mean log exports overall and by first sample appearance.
    """
    first_year = data.groupby("pair_id").year.transform("min")
    annual = data.groupby("year").agg(
        observations=("pair_id", "size"),
        pairs=("pair_id", "nunique"),
        mean_log_trade=("log_trade", "mean"),
    )
    new = data.year.eq(first_year)
    annual["first_observed_mean"] = data.loc[new].groupby("year").log_trade.mean()
    annual["previously_observed_mean"] = data.loc[~new].groupby("year").log_trade.mean()
    annual["first_observed_rows"] = data.loc[new].groupby("year").size()
    annual["first_observed_rows"] = annual.first_observed_rows.fillna(0).astype(int)
    return annual


def feature_outliers(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize the observed tails of the numeric gravity features.

    Args:
        data: Cleaned observations with logged lagged size and distance features.

    Returns:
        Nonmissing counts, extrema, and selected quantiles for each feature.
    """
    features = CORRELATION_FEATURES[:5]
    summary = data[features].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    return summary[["count", "min", "1%", "25%", "50%", "75%", "99%", "max"]]


def gdp_coverage_loss(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Describe positive flows removed because a partner lacks lagged GDP.

    A partner lacks lagged GDP when its previous-year value is missing or not
    positive. Trade shares use BACI values of all positive target-year flows.

    Args:
        raw: Raw CEPII country-pair-year records, including 1995.

    Returns:
        Rows, percent of rows and percent of trade value by missing side, and
        removed rows per economy lacking GDP with the years affected.
    """
    links, _ = lagged_links(raw)
    exporter = links.log_gdp_o_lag.isna()
    importer = links.log_gdp_d_lag.isna()
    groups = {
        "Exporter GDP missing only": exporter & ~importer,
        "Importer GDP missing only": importer & ~exporter,
        "Both partners missing": exporter & importer,
        "All removed": exporter | importer,
        "Retained": ~(exporter | importer),
    }
    trade = links.tradeflow_baci
    summary = pd.DataFrame(
        {
            "rows": {name: int(mask.sum()) for name, mask in groups.items()},
            "row_share": {name: 100 * mask.mean() for name, mask in groups.items()},
            "trade_share": {
                name: 100 * trade[mask].sum() / trade.sum()
                for name, mask in groups.items()
            },
        }
    )
    economy = pd.concat([links.iso3_o[exporter], links.iso3_d[importer]])
    year = pd.concat([links.year[exporter], links.year[importer]])
    by_economy = (
        year.groupby(economy.to_numpy())
        .agg(rows="size", years="nunique", first_year="min", last_year="max")
        .rename_axis("economy")
        .sort_values(["rows", "years"], ascending=False)
    )
    return summary, by_economy


def source_columns(raw_dir: Path = RAW) -> list[str]:
    """Return every column name in the pinned CEPII file without reading rows.

    Args:
        raw_dir: Directory that holds the pinned CEPII archive.

    Returns:
        Source column names in file order.
    """
    with ZipFile(raw_dir / RELEASE) as zipped, zipped.open("Gravity_V202211.csv") as f:
        return list(pd.read_csv(f, nrows=0).columns)


def dataset_shapes(
    raw: pd.DataFrame, data: pd.DataFrame, raw_dir: Path = RAW
) -> pd.DataFrame:
    """Compare the size and year span of the source file, loaded rows and sample.

    Only the year column of the source file is read, in chunks of rows.

    Args:
        raw: Raw CEPII records returned by load_data.
        data: Prepared observations returned by clean.
        raw_dir: Directory that holds the pinned CEPII archive.

    Returns:
        Rows, columns and first and last year of the CEPII source file, the
        loaded raw data and the modelling sample.
    """
    rows, first, last = 0, [], []
    with ZipFile(raw_dir / RELEASE) as zipped, zipped.open("Gravity_V202211.csv") as f:
        for chunk in pd.read_csv(f, usecols=["year"], chunksize=500_000):
            rows += len(chunk)
            first.append(chunk.year.min())
            last.append(chunk.year.max())
    return pd.DataFrame(
        {
            "rows": [rows, len(raw), len(data)],
            "columns": [len(source_columns(raw_dir)), raw.shape[1], data.shape[1]],
            "first_year": [min(first), raw.year.min(), data.year.min()],
            "last_year": [max(last), raw.year.max(), data.year.max()],
        },
        index=["CEPII source file", "Loaded raw data", "Modelling sample"],
    )


def panel_dimensions(raw: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Count years, economies and directed pairs in loaded rows and the sample.

    Args:
        raw: Raw CEPII records returned by load_data.
        data: Prepared observations returned by clean.

    Returns:
        One column per frame with its number of years, ISO3 economies,
        country IDs where recorded, directed pairs and mean rows per year.
    """

    def count(frame: pd.DataFrame) -> dict[str, float]:
        """Count the panel dimensions of one frame.

        Args:
            frame: Country-pair-year rows with ISO3 codes and a year.

        Returns:
            Panel dimensions keyed by their display name.
        """
        ids = ["country_id_o", "country_id_d"]
        return {
            "Years": frame.year.nunique(),
            "Economies (ISO3 codes)": pd.concat([frame.iso3_o, frame.iso3_d]).nunique(),
            "Country IDs (territorial versions apart)": (
                pd.concat([frame[name] for name in ids]).nunique()
                if set(ids) <= set(frame)
                else np.nan
            ),
            "Directed pairs": len(frame[["iso3_o", "iso3_d"]].drop_duplicates()),
            "Rows per year": len(frame) / frame.year.nunique(),
        }

    return pd.DataFrame(
        {"Loaded raw data": count(raw), "Modelling sample": count(data)}
    )


def missing_screen(
    raw_dir: Path = RAW,
    years: tuple[int, int] = (1995, 2020),
    threshold: float = MISSING_THRESHOLD,
) -> pd.DataFrame:
    """Screen every source column by its share of empty cells.

    The archive is read in chunks of rows and only empty-cell counts are kept,
    so the full file is never held in memory. A cell is missing only when it
    is empty; zero is a recorded value.

    Args:
        raw_dir: Directory that holds the pinned CEPII archive.
        years: Inclusive first and last years of the rows to screen.
        threshold: Percentage of empty cells above which a column is dropped.

    Returns:
        One row per source column in file order with its empty cells, their
        percentage, whether it exceeds threshold, and how load_data uses it.
    """
    empty = pd.Series(0, index=source_columns(raw_dir))
    rows = 0
    with ZipFile(raw_dir / RELEASE) as zipped, zipped.open("Gravity_V202211.csv") as f:
        for chunk in pd.read_csv(f, chunksize=200_000, low_memory=False):
            chunk = chunk.loc[chunk.year.between(*years)]
            empty += chunk.isna().sum()
            rows += len(chunk)
    table = pd.DataFrame({"empty": empty, "missing_pct": 100 * empty / rows})
    table["over_threshold"] = table.missing_pct.gt(threshold)
    table["loaded_for"] = [
        "modelling"
        if name in COLUMNS
        else "EDA only"
        if name in EDA_COLUMNS
        else "not read"
        for name in table.index
    ]
    return table


def _kind(values: pd.Series) -> str:
    """Classify a column as text, binary or numeric.

    Args:
        values: Observed values of one column.

    Returns:
        "text" for non-numeric data, "binary" for 0/1 numbers, else "numeric".
    """
    if not is_numeric_dtype(values):
        return "text"
    return "binary" if set(values.dropna().unique()) <= {0, 1} else "numeric"


def column_overview(raw: pd.DataFrame) -> pd.DataFrame:
    """Describe the data type and completeness of each loaded source column.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        One row per loaded column with its pandas dtype, kind, purpose, percent
        missing and number of distinct values.
    """
    return pd.DataFrame(
        {
            "dtype": raw.dtypes.astype(str),
            "kind": [_kind(raw[name]) for name in raw],
            "loaded_for": [
                "EDA only" if name in EDA_COLUMNS else "modelling" for name in raw
            ],
            "missing_pct": raw.isna().mean().mul(100),
            "distinct": raw.nunique(),
        }
    )


def distance_measures(raw: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Compare alternative CEPII distances with dist on the modelling sample.

    Raw distances are matched to prepared rows by exporter, importer and year
    among existing economies, where each key occurs once.

    Args:
        raw: Raw CEPII records loaded with the EDA columns.
        data: Prepared observations returned by clean.

    Returns:
        For each alternative, the correlation of its log with log dist and the
        percentage of prepared rows where it is missing, sorted by correlation.
    """
    keys = ["iso3_o", "iso3_d", "year"]
    existing = raw.loc[
        raw.country_exists_o.eq(1) & raw.country_exists_d.eq(1),
        [*keys, "dist", *DISTANCE_COLUMNS],
    ]
    rows = data[keys].merge(existing, on=keys, how="left", validate="one_to_one")
    distances = rows[["dist", *DISTANCE_COLUMNS]]
    logs = np.log(distances.where(distances.gt(0)))
    return pd.DataFrame(
        {
            "correlation": logs[DISTANCE_COLUMNS].corrwith(logs.dist),
            "missing_pct": 100 * rows[DISTANCE_COLUMNS].isna().mean(),
        }
    ).sort_values("correlation", ascending=False)


def duplicate_counts(raw: pd.DataFrame, data: pd.DataFrame) -> pd.Series:
    """Count repeated rows and keys before and after cleaning.

    CEPII keys raw rows by country ID, which separates territorial versions
    that share one ISO3 code. The prepared data must hold one row per
    exporter, importer and year.

    Args:
        raw: Raw CEPII country-pair-year records.
        data: Prepared observations returned by clean.

    Returns:
        Counts of identical raw rows, repeated raw country-ID and ISO3
        pair-years, and repeated prepared ISO3 pair-years.
    """
    keys = ["iso3_o", "iso3_d", "year"]
    return pd.Series(
        {
            "Identical raw rows": raw.duplicated().sum(),
            "Repeated raw country-ID pair-years": raw.duplicated(
                ["country_id_o", "country_id_d", "year"]
            ).sum(),
            "Repeated raw ISO3 pair-years": raw.duplicated(keys).sum(),
            "Repeated prepared ISO3 pair-years": data.duplicated(keys).sum(),
        },
        name="rows",
    ).astype(int)


def feature_overview(data: pd.DataFrame) -> pd.DataFrame:
    """Summarise each candidate predictor present in the prepared data.

    Args:
        data: Prepared observations returned by clean.

    Returns:
        One row per predictor with its definition, kind, percent missing,
        distinct values and, for non-text predictors, descriptive statistics.
    """
    names = [name for name in FEATURES if name in data]
    stats = data[names].describe().T.reindex(names)
    return pd.DataFrame(
        {
            "definition": [FEATURE_METADATA[name][0] for name in names],
            "kind": [
                "categorical" if _kind(data[name]) == "text" else _kind(data[name])
                for name in names
            ],
            "missing_pct": data[names].isna().mean().mul(100),
            "distinct": data[names].nunique(),
            "mean": stats["mean"],
            "std": stats["std"],
            "min": stats["min"],
            "median": stats["50%"],
            "max": stats["max"],
        },
        index=names,
    )


def target_correlation(
    data: pd.DataFrame, features: list[str] = TARGET_FEATURES
) -> pd.DataFrame:
    """Correlate numeric predictors with log exports.

    Each correlation uses the rows where both the predictor and the target are
    observed. Rows are sorted by the absolute rank correlation.

    Args:
        data: Observations with log_trade and the listed predictors.
        features: Numeric predictors to correlate with the target.

    Returns:
        Pearson and Spearman correlations and the number of rows used.
    """
    rows = {}
    for name in features:
        pair = data[[name, "log_trade"]].dropna()
        rows[name] = {
            "pearson": pair[name].corr(pair.log_trade),
            "spearman": pair[name].corr(pair.log_trade, method="spearman"),
            "rows": len(pair),
        }
    table = pd.DataFrame.from_dict(rows, orient="index")
    return table.loc[table.spearman.abs().sort_values(ascending=False).index]
