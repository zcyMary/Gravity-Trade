"""Exploratory tables from raw and prepared CEPII observations."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from gravity_trade.data import (
    CSV_CHUNK_ROWS,
    DISTANCE_COLUMNS,
    MIRROR_COLUMNS,
    RELEASE,
    SIDES,
)
from gravity_trade.feature_metadata import FEATURE_METADATA
from gravity_trade.paths import RAW
from gravity_trade.preprocessing import FEATURES, TARGET_YEARS, lagged_links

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

# Exporter ("_o") and importer ("_d") versions of side-specific column stems.
_SIDE_NAMES = (("Exporter", "o"), ("Importer", "d"))
_SIZE = {
    side: [
        f"{name}_{suffix}"
        for name in (
            "gdp",
            "gdpcap",
            "gdp_ppp",
            "gdpcap_ppp",
            "gdp_ppp_pwt",
            "pop",
            "pop_pwt",
        )
    ]
    for side, suffix in _SIDE_NAMES
}
_START_UP = {
    side: [
        f"{name}_{suffix}"
        for name in ("entry_cost", "entry_proc", "entry_time", "entry_tp")
    ]
    for side, suffix in _SIDE_NAMES
}
_CODES = {
    side: [f"{name}_{suffix}" for name in ("country_id", "iso3", "iso3num")]
    for side, suffix in _SIDE_NAMES
}
_MEMBERSHIP = {
    side: [f"{name}_{suffix}" for name in ("gatt", "wto")]
    for side, suffix in _SIDE_NAMES
}
CONTINUOUS_CONCEPTS = {
    "Distance": ["dist", *DISTANCE_COLUMNS],
    "Exporter size": _SIZE["Exporter"],
    "Importer size": _SIZE["Importer"],
    "Exporter start-up costs": _START_UP["Exporter"],
    "Importer start-up costs": _START_UP["Importer"],
}
CONCEPT_GROUPS = {
    "Exporter country codes": _CODES["Exporter"],
    "Importer country codes": _CODES["Importer"],
    "Colonial ties": [
        "heg_o",
        "heg_d",
        "col_dep",
        "col_dep_ever",
        "col45",
        "comcol",
        "col_dep_end_year",
        "col_dep_end_conflict",
        "empire",
    ],
    "Shared polity": ["sibling_ever", "sibling", "sever_year", "sib_conflict"],
    "Common legal origin": [
        "comleg_posttrans",
        "comleg_pretrans",
        "transition_legalchange",
    ],
    "Exporter legal origin": ["legal_new_o", "legal_old_o"],
    "Importer legal origin": ["legal_new_d", "legal_old_d"],
    "Trade agreements": ["fta_wto", "fta_wto_raw", "rta_type", "rta_coverage"],
    "Common language": ["comlang_off", "comlang_ethno"],
    "Exporter GATT/WTO membership": _MEMBERSHIP["Exporter"],
    "Importer GATT/WTO membership": _MEMBERSHIP["Importer"],
}
# Other reports of the target flow: the leakage rule drops them.
TARGET_VERSIONS = [*MIRROR_COLUMNS, "manuf_tradeflow_baci"]
# Source columns that share no concept with another column.
UNGROUPED = [
    "year",
    "contig",
    "comrelig",
    "diplo_disagreement",
    "scaled_sci_2021",
    *(
        f"{name}_{side}"
        for name in (
            "gmt_offset_2020",
            "country_exists",
            "gdp_source",
            "pop_source",
            "main_city_source",
            "eu",
        )
        for side in SIDES
    ),
]
# Source codes stored as numbers that identify a category, not a quantity.
CATEGORICAL_CODES = {
    "iso3num_o",
    "iso3num_d",
    "legal_old_o",
    "legal_old_d",
    "legal_new_o",
    "legal_new_d",
    "pop_source_o",
    "pop_source_d",
    "gdp_source_o",
    "gdp_source_d",
    "rta_type",
    "rta_coverage",
}
# Years, counts and offsets: ordered but discrete.
DISCRETE_CODES = {
    "year",
    "col_dep_end_year",
    "sever_year",
    "gmt_offset_2020_o",
    "gmt_offset_2020_d",
    "entry_proc_o",
    "entry_proc_d",
}
TARGET = "tradeflow_baci"
# Every source column with the decision taken for modelling and the reason.
_KEEP, _TRANSFORM, _KEY, _TARGET = "keep", "keep (transformed)", "key/filter", "target"
_DROP = "drop"
FEATURE_DECISIONS: dict[str, tuple[str, str, str]] = {
    "year": ("context", _KEEP, "Captures common shocks and changing coverage."),
    "country_id_o": ("identifier", _KEY, "Joins exact previous-year GDP by entity."),
    "country_id_d": ("identifier", _KEY, "Joins exact previous-year GDP by entity."),
    "iso3_o": ("identifier", _KEY, "Pair key for the split and country effects."),
    "iso3_d": ("identifier", _KEY, "Pair key for the split and country effects."),
    "iso3num_o": ("identifier", _DROP, "Numeric duplicate of iso3_o."),
    "iso3num_d": ("identifier", _DROP, "Numeric duplicate of iso3_d."),
    "country_exists_o": (
        "identifier",
        _KEY,
        "Filter: drop entities that no longer exist.",
    ),
    "country_exists_d": (
        "identifier",
        _KEY,
        "Filter: drop entities that no longer exist.",
    ),
    "gmt_offset_2020_o": ("geography", _TRANSFORM, "Combined into time_gap."),
    "gmt_offset_2020_d": ("geography", _TRANSFORM, "Combined into time_gap."),
    "dist": ("geography", _TRANSFORM, "Core gravity distance; used as log_dist."),
    "distcap": ("geography", _DROP, "Redundant with dist."),
    "distw_harmonic": ("geography", _DROP, "Redundant with dist."),
    "distw_arithmetic": ("geography", _DROP, "Redundant with dist."),
    "distw_harmonic_jh": (
        "geography",
        _DROP,
        "Redundant with dist; structurally missing from 2013 onward.",
    ),
    "distw_arithmetic_jh": (
        "geography",
        _DROP,
        "Redundant with dist; structurally missing from 2013 onward.",
    ),
    "main_city_source_o": (
        "metadata",
        _DROP,
        "Documents a data source, not a country trait.",
    ),
    "main_city_source_d": (
        "metadata",
        _DROP,
        "Documents a data source, not a country trait.",
    ),
    "contig": ("geography", _KEEP, "Shared border; strong positive contrast."),
    "diplo_disagreement": ("policy", _KEEP, "Political distance between partners."),
    "scaled_sci_2021": ("social", _DROP, "Measured in 2021, after every target year."),
    "comlang_off": ("culture", _KEEP, "Common official language."),
    "comlang_ethno": ("culture", _KEEP, "Common spoken language."),
    "comcol": ("history", _KEEP, "Common coloniser."),
    "col45": ("history", _KEEP, "Colonial link after 1945."),
    "legal_old_o": (
        "institutions",
        _KEEP,
        "Legal origin before transition; marks former socialist law.",
    ),
    "legal_old_d": (
        "institutions",
        _KEEP,
        "Legal origin before transition; marks former socialist law.",
    ),
    "legal_new_o": ("institutions", _KEEP, "Legal origin, as a category."),
    "legal_new_d": ("institutions", _KEEP, "Legal origin, as a category."),
    "comleg_pretrans": (
        "institutions",
        _KEEP,
        "Common legal origin before transition; V = 0.77 with posttrans.",
    ),
    "comleg_posttrans": ("institutions", _KEEP, "Common legal origin today."),
    "transition_legalchange": (
        "institutions",
        _DROP,
        "Derivable from the two legal flags.",
    ),
    "comrelig": ("culture", _KEEP, "Religious proximity index."),
    "heg_o": ("history", _KEEP, "Exporter was the coloniser: direction of the tie."),
    "heg_d": ("history", _KEEP, "Importer was the coloniser: direction of the tie."),
    "col_dep_ever": (
        "history",
        _DROP,
        "Equals heg_o + heg_d; collinear with the kept pair.",
    ),
    "col_dep": ("history", _KEEP, "Dependency still in force."),
    "col_dep_end_year": (
        "history",
        _DROP,
        "Structurally missing: defined only for colonial pairs.",
    ),
    "col_dep_end_conflict": (
        "history",
        _DROP,
        "Structurally missing: defined only for colonial pairs.",
    ),
    "empire": (
        "history",
        _DROP,
        "Structurally missing: defined only for territories of one empire.",
    ),
    "sibling_ever": ("history", _KEEP, "Shared past polity."),
    "sibling": ("history", _KEEP, "Still part of the same polity."),
    "sever_year": (
        "history",
        _DROP,
        "Structurally missing: defined only for pairs that were one country.",
    ),
    "sib_conflict": (
        "history",
        _DROP,
        "Structurally missing: defined only for pairs that were one country.",
    ),
    "pop_o": ("size", _TRANSFORM, "Lagged one year and logged."),
    "pop_d": ("size", _TRANSFORM, "Lagged one year and logged."),
    "gdp_o": ("size", _TRANSFORM, "Core gravity mass; lagged one year and logged."),
    "gdp_d": ("size", _TRANSFORM, "Core gravity mass; lagged one year and logged."),
    "gdpcap_o": ("size", _DROP, "Equals GDP over population, both already used."),
    "gdpcap_d": ("size", _DROP, "Equals GDP over population, both already used."),
    "pop_source_o": ("metadata", _DROP, "Documents a data source."),
    "pop_source_d": ("metadata", _DROP, "Documents a data source."),
    "gdp_source_o": ("metadata", _DROP, "Documents a data source."),
    "gdp_source_d": ("metadata", _DROP, "Documents a data source."),
    "gdp_ppp_o": ("size", _DROP, "Alternative GDP measure; redundant, lower coverage."),
    "gdp_ppp_d": ("size", _DROP, "Alternative GDP measure; redundant, lower coverage."),
    "gdpcap_ppp_o": ("size", _DROP, "Alternative per-capita measure; redundant."),
    "gdpcap_ppp_d": ("size", _DROP, "Alternative per-capita measure; redundant."),
    "pop_pwt_o": ("size", _DROP, "Alternative population; redundant, lower coverage."),
    "pop_pwt_d": ("size", _DROP, "Alternative population; redundant, lower coverage."),
    "gdp_ppp_pwt_o": (
        "size",
        _DROP,
        "Alternative GDP measure; redundant, lower coverage.",
    ),
    "gdp_ppp_pwt_d": (
        "size",
        _DROP,
        "Alternative GDP measure; redundant, lower coverage.",
    ),
    "gatt_o": ("policy", _KEEP, "GATT membership."),
    "gatt_d": ("policy", _KEEP, "GATT membership."),
    "wto_o": ("policy", _KEEP, "WTO membership."),
    "wto_d": ("policy", _KEEP, "WTO membership."),
    "eu_o": ("policy", _KEEP, "EU membership."),
    "eu_d": ("policy", _KEEP, "EU membership."),
    "fta_wto": ("policy", _KEEP, "Trade agreement in force."),
    "fta_wto_raw": ("policy", _DROP, "Unharmonised version of fta_wto."),
    "rta_coverage": (
        "policy",
        _DROP,
        "Structurally missing: defined only for pairs with an agreement.",
    ),
    "rta_type": (
        "policy",
        _DROP,
        "Structurally missing: defined only for pairs with an agreement.",
    ),
    "entry_cost_o": (
        "business",
        _DROP,
        "Structurally missing: not published before 2003 or in 2020.",
    ),
    "entry_cost_d": (
        "business",
        _DROP,
        "Structurally missing: not published before 2003 or in 2020.",
    ),
    "entry_proc_o": (
        "business",
        _DROP,
        "Structurally missing: not published before 2003 or in 2020.",
    ),
    "entry_proc_d": (
        "business",
        _DROP,
        "Structurally missing: not published before 2003 or in 2020.",
    ),
    "entry_time_o": (
        "business",
        _DROP,
        "Structurally missing: not published before 2003 or in 2020.",
    ),
    "entry_time_d": (
        "business",
        _DROP,
        "Structurally missing: not published before 2003 or in 2020.",
    ),
    "entry_tp_o": (
        "business",
        _DROP,
        "Structurally missing: not published before 2003 or in 2020.",
    ),
    "entry_tp_d": (
        "business",
        _DROP,
        "Structurally missing: not published before 2003 or in 2020.",
    ),
    "tradeflow_comtrade_o": (
        "trade",
        _DROP,
        "Leakage: same-year report of the target.",
    ),
    "tradeflow_comtrade_d": (
        "trade",
        _DROP,
        "Leakage: same-year report of the target.",
    ),
    "tradeflow_baci": ("trade", _TARGET, "Prediction target, modelled in logs."),
    "manuf_tradeflow_baci": ("trade", _DROP, "Leakage: a component of the target."),
    "tradeflow_imf_o": ("trade", _DROP, "Leakage: same-year report of the target."),
    "tradeflow_imf_d": ("trade", _DROP, "Leakage: same-year report of the target."),
}
# Thresholds applied to every source column, measured on the study population.
REDUNDANT_SPEARMAN = 0.9
MAX_MISSING_PCT = 30.0
# Fewest complete rows for Cramér's V or the correlation ratio.
MIN_ASSOCIATION_ROWS = 30
# Tukey outlier fences, in interquartile ranges beyond the quartiles.
TUKEY_FENCE = 1.5
# Quantile bins of log distance and equal-sized groups of combined GDP in
# distance_by_gdp.
DISTANCE_BINS = 25
GDP_GROUPS = ["Low GDP product", "Middle GDP product", "High GDP product"]
LEAKAGE = "1 leakage"
DEFINITION_FUTURE = "2 measured after the target year"
DEFINITION_DETERMINED = "3 determined by kept columns"
DEFINITION_METADATA = "4 not an attribute of the pair"
DEFINITION_SUPERSEDED = "5 superseded version"
COVERAGE = "6 low coverage"
REDUNDANT = "7 redundant"
PASSES = "passes all rules"
RULES = {
    LEAKAGE: "Another report of the target flow",
    DEFINITION_FUTURE: "Measured after every target year",
    DEFINITION_DETERMINED: "An exact function of kept columns",
    DEFINITION_METADATA: "Documents a source or a code, not the pair",
    DEFINITION_SUPERSEDED: "Same variable before CEPII harmonised it",
    COVERAGE: f"Missing in more than {MAX_MISSING_PCT:g}% of study rows",
    REDUNDANT: f"|Spearman with a kept measure of the same quantity| >= "
    f"{REDUNDANT_SPEARMAN}",
}
# Rules decided by definition rather than by a measured value.
DEFINITIONAL_RULES = {
    "scaled_sci_2021": DEFINITION_FUTURE,
    "gdpcap_o": DEFINITION_DETERMINED,
    "gdpcap_d": DEFINITION_DETERMINED,
    "col_dep_ever": DEFINITION_DETERMINED,
    "transition_legalchange": DEFINITION_DETERMINED,
    "iso3num_o": DEFINITION_METADATA,
    "iso3num_d": DEFINITION_METADATA,
    "main_city_source_o": DEFINITION_METADATA,
    "main_city_source_d": DEFINITION_METADATA,
    "pop_source_o": DEFINITION_METADATA,
    "pop_source_d": DEFINITION_METADATA,
    "gdp_source_o": DEFINITION_METADATA,
    "gdp_source_d": DEFINITION_METADATA,
    "fta_wto_raw": DEFINITION_SUPERSEDED,
}
# Kept counterpart used to measure the redundancy of a dropped column.
COUNTERPARTS = {
    "distcap": "dist",
    "distw_harmonic": "dist",
    "distw_arithmetic": "dist",
    "distw_harmonic_jh": "dist",
    "distw_arithmetic_jh": "dist",
    "gdp_ppp_o": "gdp_o",
    "gdp_ppp_d": "gdp_d",
    "gdpcap_ppp_o": "gdpcap_o",
    "gdpcap_ppp_d": "gdpcap_d",
    "pop_pwt_o": "pop_o",
    "pop_pwt_d": "pop_d",
    "gdp_ppp_pwt_o": "gdp_o",
    "gdp_ppp_pwt_d": "gdp_d",
}


def active_links(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep cross-border observations between existing economies in target years.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        Raw observations restricted to existing cross-border country pairs.
    """
    return raw.loc[
        raw.year.between(*TARGET_YEARS)
        & raw.country_exists_o.eq(1)
        & raw.country_exists_d.eq(1)
        & raw.iso3_o.notna()
        & raw.iso3_d.notna()
        & raw.iso3_o.ne(raw.iso3_d)
    ]


def reciprocal_trade(data: pd.DataFrame) -> pd.DataFrame:
    """Return one pair-year with both trade directions observed per row.

    A is the alphabetically first ISO code. Duplicate direction-year rows, if
    present, are averaged on the log scale before requiring both directions.

    Args:
        data: Prepared directed observations with pair_id, year, iso3_o,
            iso3_d and log_trade.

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
    rows["bin"] = pd.qcut(rows.log_dist, DISTANCE_BINS, labels=False, duplicates="drop")
    rows["gdp_group"] = pd.qcut(
        rows.log_gdp_o_lag + rows.log_gdp_d_lag,
        len(GDP_GROUPS),
        labels=GDP_GROUPS,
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
        for chunk in pd.read_csv(f, usecols=["year"], chunksize=CSV_CHUNK_ROWS):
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
        One row per loaded column with its pandas dtype, kind, percent missing
        and number of distinct values.
    """
    return pd.DataFrame(
        {
            "dtype": raw.dtypes.astype(str),
            "kind": [_kind(raw[name]) for name in raw],
            "missing_pct": raw.isna().mean().mul(100),
            "distinct": raw.nunique(),
        }
    )


def concept_associations(
    study: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Compare the versions of each concept on the study population.

    Continuous concepts use Spearman rank correlation. Categorical concepts
    treat every column as a category and use bias-corrected Cramér's V, which
    applies to binary flags and arbitrary codes alike; for a binary pair it
    equals the absolute correlation.

    Args:
        study: Rows returned by study_population.

    Returns:
        Association matrices keyed by concept, each with its measure in
        attrs["measure"], and one row per column with its decision, its
        strongest association with another kept column of the concept, its
        association with log exports (Spearman or correlation ratio) and its
        percent missing.
    """
    target = np.log(study[TARGET].to_numpy(dtype=float))
    matrices, rows = {}, []
    for group, names in CONTINUOUS_CONCEPTS.items():
        matrix = study[names].corr(method="spearman")
        matrix.attrs["measure"] = "Spearman"
        matrices[group] = matrix
    columns = [name for group in CONCEPT_GROUPS.values() for name in group]
    codes = {name: pd.factorize(study[name].astype("string"))[0] for name in columns}
    for group, names in CONCEPT_GROUPS.items():
        matrix = pd.DataFrame(
            [
                [1.0 if a == b else _cramers_v(codes[a], codes[b]) for b in names]
                for a in names
            ],
            index=names,
            columns=names,
        )
        matrix.attrs["measure"] = "Cramér's V"
        matrices[group] = matrix
    log_trade = pd.Series(target, index=study.index)
    for group, matrix in matrices.items():
        names = list(matrix.columns)
        kept = [name for name in names if FEATURE_DECISIONS[name][1] != _DROP]
        continuous = group in CONTINUOUS_CONCEPTS
        for name in names:
            others = matrix.loc[name, [k for k in kept if k != name]]
            rows.append(
                {
                    "concept": group,
                    "column": name,
                    "measure": matrix.attrs["measure"],
                    "decision": FEATURE_DECISIONS[name][1],
                    "max_with_kept": others.max() if len(others) else np.nan,
                    "log_trade_assoc": (
                        study[name].corr(log_trade, method="spearman")
                        if continuous
                        else _correlation_ratio(codes[name], target)
                    ),
                    "missing_pct": 100 * study[name].isna().mean(),
                }
            )
    return matrices, pd.DataFrame(rows).set_index(["concept", "column"])


def duplicate_comparison(raw: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Compare duplicate row and key counts before and after cleaning.

    Args:
        raw: Loaded observations before cleaning.
        data: Prepared modelling observations.

    Returns:
        Duplicate counts by stage. A missing count means the required key
        fields are unavailable in that stage.
    """
    country_ids = ["country_id_o", "country_id_d", "year"]
    iso3_ids = ["iso3_o", "iso3_d", "year"]
    counts = {}
    for label, frame in (("Before cleaning", raw), ("After cleaning", data)):
        counts[label] = {
            "Identical rows": frame.duplicated().sum(),
            "Repeated CEPII country-ID pair-years": (
                frame.duplicated(country_ids).sum()
                if set(country_ids) <= set(frame)
                else pd.NA
            ),
            "Repeated ISO3 pair-years": frame.duplicated(iso3_ids).sum(),
        }
    return pd.DataFrame(counts, dtype="Int64").rename_axis("Duplicate check")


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


def column_roles(raw: pd.DataFrame) -> dict[str, pd.Index]:
    """Split source columns by meaning rather than by storage type.

    Country identifiers and source or legal codes are categories even when
    stored as numbers; years, counts and offsets are discrete but ordered.

    Args:
        raw: Raw CEPII records with every source column.

    Returns:
        Disjoint column groups covering every column: "binary" 0/1 flags,
        "discrete" ordered codes, "nominal" categories and "measurement"
        continuous quantities.
    """
    kinds = pd.Series({name: _kind(raw[name]) for name in raw})
    binary = kinds.index[kinds.eq("binary") & ~kinds.index.isin(CATEGORICAL_CODES)]
    discrete = pd.Index([name for name in raw if name in DISCRETE_CODES])
    nominal = pd.Index(
        [
            name
            for name in raw
            if (kinds[name] == "text" or name in CATEGORICAL_CODES)
            and name not in DISCRETE_CODES
        ]
    )
    used = binary.union(discrete).union(nominal)
    measurement = pd.Index([name for name in raw if name not in used])
    return {
        "binary": binary,
        "discrete": discrete,
        "nominal": nominal,
        "measurement": measurement,
    }


def measurement_summary(frame: pd.DataFrame, columns: pd.Index) -> pd.DataFrame:
    """Describe continuous columns with tail percentiles, gaps and zeros.

    Args:
        frame: Observations holding the columns.
        columns: Continuous columns to describe.

    Returns:
        One row per column with observed, missing and zero counts and the
        usual descriptive statistics including the 1st and 99th percentiles.
    """
    values = frame[columns]
    table = values.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T
    table = table.rename(columns={"count": "observed"})
    table.insert(1, "missing", values.isna().sum())
    table.insert(2, "zero", values.eq(0).sum())
    return table


def binary_summary(frame: pd.DataFrame, columns: pd.Index) -> pd.DataFrame:
    """Count zeros, ones, gaps and unexpected values of 0/1 flags.

    Args:
        frame: Observations holding the columns.
        columns: Binary indicator columns.

    Returns:
        One row per flag with its counts and the share of all rows equal to one.
    """
    rows = {}
    for name in columns:
        values = frame[name]
        zero, one, missing = values.eq(0).sum(), values.eq(1).sum(), values.isna().sum()
        rows[name] = {
            "0": zero,
            "1": one,
            "missing": missing,
            "other": len(values) - zero - one - missing,
            "1_pct_of_all": 100 * one / len(values),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def frequency_table(
    frame: pd.DataFrame, columns: pd.Index, *, top: int = 3
) -> pd.DataFrame:
    """Show the most frequent values and their counts in separate columns.

    Args:
        frame: Observations holding the categorical and discrete columns.
        columns: Columns to summarize.
        top: Maximum number of observed levels to display per variable.

    Returns:
        One row per variable, with paired value and count columns for each rank.
    """
    if top < 1:
        raise ValueError("top must be at least one")

    rows = []
    for name in columns:
        values = frame[name]
        counts = values.value_counts()
        row = {
            "Variable": name,
            "Distinct values": len(counts),
            "Missing rows": values.isna().sum(),
        }
        for rank in range(1, top + 1):
            value = counts.index[rank - 1] if rank <= len(counts) else "—"
            count = int(counts.iloc[rank - 1]) if rank <= len(counts) else "—"
            row[f"Value {rank}"] = value
            row[f"Rows {rank}"] = count
        row["Other observed rows"] = counts.iloc[top:].sum()
        rows.append(row)
    return pd.DataFrame(rows).set_index("Variable")


def quality_checks(raw: pd.DataFrame) -> pd.Series:
    """Count duplicate keys and values outside their valid domain.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        Number of rows failing each check.
    """
    key = ["country_id_o", "country_id_d", "year"]
    cross_border = raw.iso3_o.ne(raw.iso3_d)
    return pd.Series(
        {
            "Extra identical rows": raw.duplicated().sum(),
            "Extra country-ID pair-years": raw.duplicated(key).sum(),
            "Extra ISO3 pair-years": raw.duplicated(["iso3_o", "iso3_d", "year"]).sum(),
            "Rows with missing key fields": raw[key].isna().any(axis=1).sum(),
            "Negative BACI values": raw.tradeflow_baci.lt(0).sum(),
            "Nonpositive GDP (exporter)": raw.gdp_o.le(0).sum(),
            "Nonpositive GDP (importer)": raw.gdp_d.le(0).sum(),
            "Nonpositive cross-border distance": raw.loc[cross_border, "dist"]
            .le(0)
            .sum(),
            "Contiguity outside {0, 1}": (
                raw.contig.notna() & ~raw.contig.isin([0, 1])
            ).sum(),
            "Common religion outside [0, 1]": (
                raw.comrelig.notna() & ~raw.comrelig.between(0, 1)
            ).sum(),
        },
        name="rows",
    ).astype(int)


def target_counts(target: pd.Series) -> pd.DataFrame:
    """Separate missing, zero, negative and positive values of the target.

    Args:
        target: Raw BACI trade values.

    Returns:
        Row counts and percentage shares of each outcome type.
    """
    counts = pd.Series(
        {
            "Missing": target.isna().sum(),
            "Zero": target.eq(0).sum(),
            "Negative": target.lt(0).sum(),
            "Positive": target.gt(0).sum(),
        }
    )
    return pd.DataFrame({"rows": counts, "share_pct": 100 * counts / len(target)})


def annual_target(raw: pd.DataFrame) -> pd.DataFrame:
    """Summarize BACI coverage and positive trade totals by year.

    Args:
        raw: Raw CEPII country-pair-year records.

    Returns:
        Rows, recorded values, percent missing, median and total positive
        trade for each year.
    """
    by_year = raw.groupby("year").tradeflow_baci
    annual = by_year.agg(rows="size", recorded="count", median_baci="median")
    annual["missing_pct"] = 100 * (1 - annual.recorded / annual.rows)
    annual["positive_total"] = (
        raw.tradeflow_baci.where(raw.tradeflow_baci.gt(0))
        .groupby(raw.year)
        .sum(min_count=1)
    )
    return annual


def country_target_coverage(raw: pd.DataFrame, side: str = "o") -> pd.DataFrame:
    """Rank economies by the share of their rows with missing BACI.

    Args:
        raw: Raw CEPII country-pair-year records.
        side: "o" for exporters or "d" for importers.

    Returns:
        Rows, recorded values, percent missing and whether the entity exists,
        sorted with the least covered economies first.
    """
    groups = raw.groupby(f"iso3_{side}")
    table = groups.tradeflow_baci.agg(rows="size", recorded="count")
    table["missing_pct"] = 100 * (1 - table.recorded / table.rows)
    table["exists_share"] = groups[f"country_exists_{side}"].mean()
    return table.sort_values(["missing_pct", "rows"], ascending=False)


def study_population(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the rows the research question covers, with every source column.

    These are positive BACI exports between two existing economies in
    1996-2020, the same rows clean starts from before it requires lagged GDP.
    Lagged GDP and population are attached for later checks.

    Args:
        raw: Raw CEPII records, including 1995 for the lags.

    Returns:
        Study rows and the row count after each scope filter.
    """
    study, counts = lagged_links(raw)
    return study, pd.Series(counts, name="rows")


def missing_by_scope(raw: pd.DataFrame, study: pd.DataFrame) -> pd.DataFrame:
    """Compare missing shares in the raw window and in the study population.

    Args:
        raw: Raw CEPII country-pair-year records.
        study: Rows returned by study_population.

    Returns:
        Percent missing per source column in each frame, sorted by the study
        share.
    """
    table = pd.DataFrame(
        {
            "raw_missing_pct": raw.isna().mean().mul(100),
            "study_missing_pct": study[raw.columns].isna().mean().mul(100),
        }
    )
    return table.sort_values("study_missing_pct", ascending=False)


def ordered_associations(
    frame: pd.DataFrame, outcome: pd.Series, columns: pd.Index
) -> pd.DataFrame:
    """Correlate each numeric or ordered column with the outcome separately.

    Each column uses the rows where it is observed, so coverage can differ.

    Args:
        frame: Observations aligned with outcome.
        outcome: Outcome values, for example log positive trade.
        columns: Numeric or ordered columns.

    Returns:
        Pearson and Spearman correlations and the rows matched per column.
    """
    rows = {}
    for name in columns:
        x = frame[name].dropna()
        y = outcome.loc[x.index]
        defined = x.nunique() > 1 and y.nunique() > 1
        rows[name] = {
            "Pearson": x.corr(y) if defined else np.nan,
            "Spearman": x.corr(y, method="spearman") if defined else np.nan,
            "matched_rows": len(x),
            "missing_rows": len(outcome) - len(x),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _trade_statistics(values: pd.Series, label: str) -> dict[str, float | int]:
    """Return separately named outcome statistics for one group.

    Args:
        values: Outcome values in the group.
        label: Prefix for the returned keys, such as "0" or "rank_1".

    Returns:
        Row count, mean and median keyed by "<label>_rows", "<label>_mean"
        and "<label>_median".
    """
    return {
        f"{label}_rows": len(values),
        f"{label}_mean": values.mean(),
        f"{label}_median": values.median(),
    }


def binary_associations(
    frame: pd.DataFrame,
    outcome: pd.Series,
    columns: pd.Index,
) -> pd.DataFrame:
    """Summarize the outcome for each value of every binary flag.

    Args:
        frame: Observations aligned with outcome.
        outcome: Outcome values.
        columns: Binary indicator columns.

    Returns:
        One row per flag with the row count, mean and median outcome for 0, 1
        and missing, and the mean difference between ones and zeros.
    """
    rows = {}
    for name in columns:
        x = frame[name]
        groups = {
            "0": outcome[x.eq(0)],
            "1": outcome[x.eq(1)],
            "missing": outcome[x.isna()],
        }
        stats: dict[str, int | float] = {}
        for label, values in groups.items():
            stats.update(_trade_statistics(values, label))
        stats["mean_1_minus_0"] = groups["1"].mean() - groups["0"].mean()
        rows[name] = stats
    return pd.DataFrame.from_dict(rows, orient="index")


def nominal_associations(
    frame: pd.DataFrame,
    outcome: pd.Series,
    columns: pd.Index,
    top: int = 3,
) -> pd.DataFrame:
    """Summarize the outcome for the most frequent levels of each category.

    Args:
        frame: Observations aligned with outcome.
        outcome: Outcome values.
        columns: Nominal columns.
        top: Number of most frequent levels to show.

    Returns:
        One row per column with the level, row count, mean and median outcome
        for each of the top levels.
    """
    rows = {}
    for name in columns:
        x = frame[name]
        levels = x.value_counts(dropna=True).head(top).index
        stats: dict[str, str | int | float] = {}
        for rank in range(top):
            label = f"rank_{rank + 1}"
            present = rank < len(levels)
            value = levels[rank] if present else "—"
            values = outcome[x.eq(value)] if present else outcome.iloc[:0]
            stats[f"{label}_value"] = str(value)
            stats.update(_trade_statistics(values, label))
        rows[name] = stats
    return pd.DataFrame.from_dict(rows, orient="index")


def _cramers_v(left: np.ndarray, right: np.ndarray) -> float:
    """Return bias-corrected Cramér's V for two factorized label arrays.

    Args:
        left: Integer codes, with -1 for missing.
        right: Integer codes, with -1 for missing.

    Returns:
        Association on a 0-1 scale, NaN with fewer than
        MIN_ASSOCIATION_ROWS rows or one level.
    """
    valid = (left >= 0) & (right >= 0)
    n = valid.sum()
    if n < MIN_ASSOCIATION_ROWS:
        return np.nan
    a, a_levels = pd.factorize(left[valid])
    b, b_levels = pd.factorize(right[valid])
    rows, cols = len(a_levels), len(b_levels)
    if min(rows, cols) < 2:
        return np.nan
    observed = np.bincount(a * cols + b, minlength=rows * cols).reshape(rows, cols)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / n
    phi_squared = np.sum((observed - expected) ** 2 / expected) / n
    bias = (rows - 1) * (cols - 1) / (n - 1)
    adjusted_rows = rows - (rows - 1) ** 2 / (n - 1)
    adjusted_cols = cols - (cols - 1) ** 2 / (n - 1)
    scale = min(adjusted_rows - 1, adjusted_cols - 1)
    return np.sqrt(max(phi_squared - bias, 0) / scale) if scale > 0 else np.nan


def _correlation_ratio(labels: np.ndarray, values: np.ndarray) -> float:
    """Return the correlation ratio (eta) of numeric values across categories.

    Args:
        labels: Integer codes, with -1 for missing.
        values: Numeric values, NaN for missing.

    Returns:
        Eta on a 0-1 scale, NaN with fewer than MIN_ASSOCIATION_ROWS rows
        or no variation.
    """
    valid = (labels >= 0) & np.isfinite(values)
    if valid.sum() < MIN_ASSOCIATION_ROWS:
        return np.nan
    codes, levels = pd.factorize(labels[valid])
    centered = values[valid] - values[valid].mean()
    total = np.dot(centered, centered)
    if len(levels) < 2 or total <= 0:
        return np.nan
    between = np.sum(np.bincount(codes, weights=centered) ** 2 / np.bincount(codes))
    return float(np.sqrt(np.clip(between / total, 0, 1)))


def association_matrices(
    frame: pd.DataFrame, ranked: pd.Index, nominal: pd.Index
) -> dict[str, pd.DataFrame]:
    """Compute pairwise associations suited to each pair of column types.

    Each cell uses the rows where both columns are observed and is blank
    with fewer than 30 such rows or no variation.

    Args:
        frame: Observations, usually a random sample.
        ranked: Numeric, ordered and binary columns.
        nominal: Nominal columns.

    Returns:
        "spearman" among ranked columns, "cramers_v" among nominal columns and
        "eta" with nominal rows and ranked columns.
    """
    spearman = frame[ranked].corr(method="spearman", min_periods=30)
    codes = {name: pd.factorize(frame[name])[0] for name in nominal}
    values = {
        name: frame[name].to_numpy(dtype=float, na_value=np.nan) for name in ranked
    }
    cramers = pd.DataFrame(np.nan, index=nominal, columns=nominal)
    for i, left in enumerate(nominal):
        for right in nominal[i:]:
            score = _cramers_v(codes[left], codes[right])
            cramers.loc[left, right] = cramers.loc[right, left] = score
    eta = pd.DataFrame(
        {
            variable: [_correlation_ratio(codes[c], values[variable]) for c in nominal]
            for variable in ranked
        },
        index=nominal,
    )
    return {"spearman": spearman, "cramers_v": cramers, "eta": eta}


def outlier_shares(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Count values beyond the Tukey fences, in levels and in logs.

    A large drop after the log shows that the "outliers" are the long right
    tail of a skewed quantity rather than isolated errors.

    Args:
        frame: Observations holding the columns.
        columns: Positive continuous columns.

    Returns:
        Percent of observed values outside the Tukey fences and skewness,
        before and after taking natural logs of positive values.
    """

    def beyond(values: pd.Series) -> float:
        """Return the percent of values outside the Tukey fences.

        Args:
            values: Observed values of one column.

        Returns:
            Percent of values more than TUKEY_FENCE interquartile ranges
            below Q1 or above Q3.
        """
        q1, q3 = values.quantile([0.25, 0.75])
        fence = TUKEY_FENCE * (q3 - q1)
        return 100 * (values.lt(q1 - fence) | values.gt(q3 + fence)).mean()

    rows = {}
    for name in columns:
        values = frame[name].dropna()
        logs = np.log(values[values.gt(0)])
        rows[name] = {
            "observed": len(values),
            "nonpositive": int(values.le(0).sum()),
            "outside_fences_pct": beyond(values),
            "outside_fences_log_pct": beyond(logs),
            "skew": values.skew(),
            "skew_log": logs.skew(),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _apply_rule(row: pd.Series) -> str:
    """Return the first selection rule that a source column fails.

    Args:
        row: One source column's decision, missing share and Spearman with its
            counterpart, indexed by column name.

    Returns:
        The label of the first failed rule, the key or target decision, or
        PASSES.
    """
    if row.decision in (_KEY, _TARGET):
        return row.decision
    if row.name in TARGET_VERSIONS:
        return LEAKAGE
    if row.name in DEFINITIONAL_RULES:
        return DEFINITIONAL_RULES[row.name]
    if row.missing_pct > MAX_MISSING_PCT:
        return COVERAGE
    if abs(row.spearman_counterpart) >= REDUNDANT_SPEARMAN:
        return REDUNDANT
    return PASSES


def _screening_rules(study: pd.DataFrame, source_fields: pd.DataFrame) -> pd.DataFrame:
    """Recalculate threshold statistics and apply the ordered feature rules.

    Args:
        study: Observations the statistics are measured on.
        source_fields: One row per source column with its decision.

    Returns:
        source_fields with the missing share, the counterpart column, their
        Spearman correlation and the first failed rule.
    """
    table = source_fields.copy()
    table["missing_pct"] = study[table.index].isna().mean().mul(100)
    table["counterpart"] = pd.Series(COUNTERPARTS).reindex(table.index)
    table["spearman_counterpart"] = [
        study[name].corr(study[other], method="spearman")
        if isinstance(other, str) and other in study
        else np.nan
        for name, other in table.counterpart.items()
    ]
    table["rule"] = table.apply(_apply_rule, axis=1)
    return table


def feature_decisions(study: pd.DataFrame) -> pd.DataFrame:
    """Apply the selection rules to every source column and tabulate evidence.

    Rules are checked in order: leakage, the definitional rules, coverage and
    redundancy. The first rule a column fails is reported. Spearman with the
    target uses log exports and skips category codes.

    Args:
        study: Rows returned by study_population.

    Returns:
        One row per source column, in source order, with its group, decision,
        rule, reason, percent missing, Spearman with the target and Spearman
        with the kept column measuring the same quantity.

    Raises:
        ValueError: If a decision differs from the one the rules imply.
    """
    table = pd.DataFrame.from_dict(
        FEATURE_DECISIONS, orient="index", columns=["group", "decision", "reason"]
    ).reindex([name for name in study if name in FEATURE_DECISIONS])
    target = np.log(study[TARGET])
    table = _screening_rules(study, table)
    table["spearman_target"] = [
        np.nan
        if name in CATEGORICAL_CODES
        or table.at[name, "decision"] in (_KEY, _TARGET)
        or not pd.api.types.is_numeric_dtype(study[name])
        or study[name].nunique() < 2
        else study[name].corr(target, method="spearman")
        for name in table.index
    ]
    implied = np.where(table.rule.isin(list(RULES)), _DROP, "keep")
    stated = np.where(table.decision.eq(_DROP), _DROP, "keep")
    model = ~table.decision.isin([_KEY, _TARGET])
    mismatch = table.index[model & (implied != stated)]
    if len(mismatch):
        raise ValueError(f"Decisions differ from the rules for {list(mismatch)}")
    columns = ["group", "decision", "rule", "reason", "missing_pct"]
    return table[[*columns, "spearman_target", "counterpart", "spearman_counterpart"]]


def _screening_summary(audit: pd.DataFrame, row_count: int) -> dict[str, str]:
    """Format the screening counts and values nearest the selection thresholds.

    Args:
        audit: Screening table returned by _screening_rules.
        row_count: Number of observations the statistics were measured on.

    Returns:
        Formatted counts and threshold-adjacent values, keyed by description.
    """
    kept = audit.rule.eq(PASSES)
    coverage = audit.rule.eq(COVERAGE)
    redundancy = audit.rule.eq(REDUNDANT)
    kept_missing = audit.loc[kept, "missing_pct"].max()
    dropped_missing = audit.loc[coverage, "missing_pct"].min()
    dropped_spearman = audit.loc[redundancy, "spearman_counterpart"].abs().min()
    return {
        "Study rows": f"{row_count:,}",
        "Source fields retained": f"{kept.sum():,}",
        f"Fields dropped for missingness (>{MAX_MISSING_PCT:g}%)": str(coverage.sum()),
        (
            "Fields dropped for redundancy "
            f"(absolute Spearman ≥ {REDUNDANT_SPEARMAN:g})"
        ): str(redundancy.sum()),
        "Highest missing share among retained fields": f"{kept_missing:.2f}%",
        "Lowest missing share among fields dropped for missingness": (
            f"{dropped_missing:.2f}%"
        ),
        "Lowest absolute Spearman among fields dropped for redundancy": (
            f"{dropped_spearman:.4f}"
        ),
    }


def compare_feature_screening(
    full_audit: pd.DataFrame, full_row_count: int, training_study: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare the full-sample screening audit with training-only decisions.

    Args:
        full_audit: Full study audit returned by feature_decisions.
        full_row_count: Number of observations in the full study population.
        training_study: Study observations belonging to training country pairs.

    Returns:
        A display-ready summary and a table of fields whose first rule changed.
    """
    training_audit = _screening_rules(training_study, full_audit)
    rules = pd.DataFrame(
        {
            "Full-sample rule": full_audit.rule,
            "Training-only rule": training_audit.rule,
        }
    )
    changed_rules = rules.loc[full_audit.rule.ne(training_audit.rule)]
    changed_decisions = full_audit.rule.eq(PASSES).ne(training_audit.rule.eq(PASSES))
    comparison = pd.DataFrame(
        {
            "Full study sample": _screening_summary(full_audit, full_row_count),
            "Training country pairs only": _screening_summary(
                training_audit, len(training_study)
            ),
        }
    )
    comparison.loc["Fields with a changed keep/drop decision"] = [
        "—",
        str(changed_decisions.sum()),
    ]
    comparison.loc["Fields with a changed rule assignment"] = [
        "—",
        str(len(changed_rules)),
    ]
    return comparison, changed_rules


def rule_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Count the columns each rule drops and state the rule.

    Args:
        table: Output of feature_decisions.

    Returns:
        One row per rule with its definition, column count and columns.
    """
    dropped = table[table.rule.isin(list(RULES))]
    grouped = dropped.groupby("rule")
    return pd.DataFrame(
        {
            "definition": pd.Series(RULES),
            "columns": grouped.size(),
            "names": grouped.apply(lambda part: ", ".join(part.index)),
        }
    ).fillna({"columns": 0, "names": ""})


def threshold_margins(study: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Compare each threshold with the kept and dropped columns either side of it.

    A threshold is well placed when every kept column lies on one side and
    every column it drops lies on the other, with a clear gap.

    Args:
        study: Rows returned by study_population.
        table: Output of feature_decisions.

    Returns:
        For coverage and redundancy: the largest value among kept predictors,
        the threshold and the smallest value among the columns the rule drops.
    """
    kept = table[table.decision.isin([_KEEP, _TRANSFORM])]
    numeric = [
        name
        for name in kept.index
        if name not in CATEGORICAL_CODES and pd.api.types.is_numeric_dtype(study[name])
    ]
    pairs = study[numeric].corr(method="spearman").abs().to_numpy(copy=True)
    np.fill_diagonal(pairs, np.nan)
    by_rule = table.groupby("rule")
    return pd.DataFrame(
        {
            "largest among kept": [
                kept.missing_pct.max(),
                np.nanmax(pairs),
            ],
            "threshold": [MAX_MISSING_PCT, REDUNDANT_SPEARMAN],
            "smallest among dropped": [
                by_rule.get_group(COVERAGE).missing_pct.min(),
                by_rule.get_group(REDUNDANT).spearman_counterpart.abs().min(),
            ],
        },
        index=[
            "Missing % of study rows",
            "|Spearman| between two columns",
        ],
    )
