"""Test pair-year matching and descriptive group contrasts."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from gravity_trade.eda import reciprocal_trade


def test_reciprocal_trade_matches_year_and_direction() -> None:
    """Retain each matching pair-year once and drop isolated directions."""
    frame = pd.DataFrame(
        {
            "iso3_o": ["AAA", "BBB", "AAA", "CCC", "AAA"],
            "iso3_d": ["BBB", "AAA", "BBB", "AAA", "BBB"],
            "pair_id": ["AAA|BBB", "AAA|BBB", "AAA|BBB", "AAA|CCC", "AAA|BBB"],
            "year": [2020, 2020, 2019, 2020, 2020],
            "log_trade": [2.0, 6.0, 1.0, 3.0, 4.0],
        }
    )
    result = reciprocal_trade(frame)
    assert result.index.tolist() == [("AAA|BBB", 2020)]
    assert result.iloc[0].to_dict() == pytest.approx({"a_to_b": 3.0, "b_to_a": 6.0})


def test_gdp_coverage_loss_counts_missing_exporter() -> None:
    """Attribute a flow removed for missing exporter GDP to that economy."""
    from gravity_trade.data import COLUMNS
    from gravity_trade.eda import gdp_coverage_loss

    rows = []
    for year in (1995, 1996):
        for origin, dest in (("AAA", "BBB"), ("BBB", "AAA"), ("CCC", "AAA")):
            row: dict[str, object] = dict.fromkeys(COLUMNS, 1.0)
            row.update(
                year=year,
                iso3_o=origin,
                iso3_d=dest,
                country_id_o=origin,
                country_id_d=dest,
                tradeflow_baci=2.0 if origin == "CCC" else 1.0,
                gdp_o=float("nan") if origin == "CCC" else 5.0,
                gdp_d=5.0,
            )
            rows.append(row)
    summary, by_economy = gdp_coverage_loss(pd.DataFrame(rows))
    assert summary.rows.to_dict() == {
        "Exporter GDP missing only": 1,
        "Importer GDP missing only": 0,
        "Both partners missing": 0,
        "All removed": 1,
        "Retained": 2,
    }
    assert summary.at["All removed", "trade_share"] == pytest.approx(50.0)
    assert by_economy.index.tolist() == ["CCC"]
    assert by_economy.loc["CCC", ["rows", "first_year"]].tolist() == [1, 1996]


def test_target_correlation_sorts_by_rank_strength() -> None:
    """Rank a monotone predictor first and ignore rows with missing values."""
    from gravity_trade.eda import target_correlation

    frame = pd.DataFrame(
        {
            "log_trade": [1.0, 2.0, 3.0, 4.0, 5.0],
            "weak": [2.0, 1.0, 4.0, 3.0, float("nan")],
            "cubic": [-1.0, -8.0, -27.0, -64.0, -125.0],
        }
    )
    table = target_correlation(frame, ["weak", "cubic"])
    assert table.index.tolist() == ["cubic", "weak"]
    assert table.at["cubic", "spearman"] == pytest.approx(-1.0)
    assert table.at["cubic", "pearson"] > -1.0
    assert table.at["weak", "rows"] == 4


@pytest.mark.parametrize(
    ("values", "kind"),
    [
        ([0.0, 1.0, 1.0], "binary"),
        ([0.5, 1.0, 2.0], "numeric"),
        (["a", "b", "a"], "text"),
    ],
)
def test_column_overview_kinds(values: list[object], kind: str) -> None:
    """Classify text, 0/1 and other numeric columns."""
    from gravity_trade.eda import column_overview

    frame = pd.DataFrame({"year": [1, 2, 3], "tradeflow_imf_o": values})
    table = column_overview(frame)
    assert table.at["tradeflow_imf_o", "kind"] == kind


def test_feature_overview_lists_present_features() -> None:
    """Describe numeric predictors and mark string predictors as categorical."""
    from gravity_trade.eda import feature_overview

    frame = pd.DataFrame(
        {"log_dist": [1.0, 3.0], "contig": [0.0, 1.0], "legal_new_o": ["1.0", "3.0"]}
    )
    table = feature_overview(frame)
    assert set(table.index) == {"log_dist", "contig", "legal_new_o"}
    assert table.at["legal_new_o", "kind"] == "categorical"
    assert table.at["contig", "kind"] == "binary"
    assert table.at["log_dist", "median"] == pytest.approx(2.0)


def test_source_columns_reads_header_only(tmp_path: Path) -> None:
    """Return the archive header without needing any data rows."""
    from zipfile import ZipFile

    from gravity_trade.data import RELEASE
    from gravity_trade.eda import source_columns

    with ZipFile(tmp_path / RELEASE, "w") as zipped:
        zipped.writestr("Gravity_V202211.csv", "year,iso3_o,iso3_d\n")
    assert source_columns(tmp_path) == ["year", "iso3_o", "iso3_d"]


def test_dataset_shapes_counts_every_source_row(tmp_path: Path) -> None:
    """Count source rows across all years and report each frame's year span."""
    from zipfile import ZipFile

    from gravity_trade.data import RELEASE
    from gravity_trade.eda import dataset_shapes

    with ZipFile(tmp_path / RELEASE, "w") as zipped:
        zipped.writestr("Gravity_V202211.csv", "year,iso3_o\n1990,A\n1995,A\n1996,B\n")
    raw = pd.DataFrame({"year": [1995, 1996], "iso3_o": ["A", "B"]})
    table = dataset_shapes(raw, raw.iloc[[1]], tmp_path)
    assert table.loc["CEPII source file"].to_list() == [3, 2, 1990, 1996]
    assert table.loc["Modelling sample"].to_list() == [1, 2, 1996, 1996]


def test_panel_dimensions_treat_directions_as_distinct_pairs() -> None:
    """Count A to B and B to A as two directed pairs of two economies."""
    from gravity_trade.eda import panel_dimensions

    rows = pd.DataFrame(
        {
            "year": [2000, 2000, 2001],
            "iso3_o": ["AAA", "BBB", "AAA"],
            "iso3_d": ["BBB", "AAA", "BBB"],
            "country_id_o": ["AAA", "BBB", "AAA"],
            "country_id_d": ["BBB", "AAA", "BBB"],
        }
    )
    table = panel_dimensions(rows, rows.drop(columns=["country_id_o", "country_id_d"]))
    assert table.at["Directed pairs", "Loaded raw data"] == 2
    assert table.at["Economies (ISO3 codes)", "Modelling sample"] == 2
    assert table.at["Rows per year", "Loaded raw data"] == 1.5
    assert pd.isna(
        table.at["Country IDs (territorial versions apart)", "Modelling sample"]
    )


def test_feature_decisions_match_loaded_columns() -> None:
    """Keep exactly the source columns that the modelling loader reads."""
    from gravity_trade.data import COLUMNS
    from gravity_trade.eda import COUNTERPARTS, DEFINITIONAL_RULES, FEATURE_DECISIONS

    used = {
        name
        for name, (_, decision, _) in FEATURE_DECISIONS.items()
        if decision != "drop"
    }
    dropped_by_design = {"gdpcap_o", "gdpcap_d"}
    assert used == set(COLUMNS) - dropped_by_design
    assert set(COUNTERPARTS) | set(DEFINITIONAL_RULES) <= set(FEATURE_DECISIONS)


def test_column_roles_partition_columns() -> None:
    """Assign every column to exactly one role, treating codes as categories."""
    from gravity_trade.eda import column_roles

    frame = pd.DataFrame(
        {
            "year": [1995, 1996, 1997],
            "iso3_o": ["AAA", "BBB", "CCC"],
            "legal_new_o": [1.0, 2.0, 3.0],
            "contig": [0, 1, 0],
            "dist": [10.0, 20.0, 35.5],
        }
    )
    roles = column_roles(frame)
    assert roles["discrete"].tolist() == ["year"]
    assert set(roles["nominal"]) == {"iso3_o", "legal_new_o"}
    assert roles["binary"].tolist() == ["contig"]
    assert roles["measurement"].tolist() == ["dist"]


def test_outlier_shares_shrink_after_log() -> None:
    """Report fewer Tukey outliers on the log scale for a lognormal tail."""
    import numpy as np

    from gravity_trade.eda import outlier_shares

    values = pd.Series(np.exp(np.random.default_rng(0).normal(size=5_000)))
    table = outlier_shares(pd.DataFrame({"x": values}), ["x"])
    assert table.at["x", "outside_fences_pct"] > table.at["x", "outside_fences_log_pct"]
    assert table.at["x", "nonpositive"] == 0


def test_binary_associations_contrast() -> None:
    """Compute the mean outcome difference between ones and zeros."""
    from gravity_trade.eda import binary_associations

    frame = pd.DataFrame({"flag": [0, 0, 1, None]})
    outcome = pd.Series([1.0, 3.0, 6.0, 9.0])
    table = binary_associations(frame, outcome, pd.Index(["flag"]))
    assert table.at["flag", "mean_1_minus_0"] == pytest.approx(4.0)
    assert table.at["flag", "missing_rows"] == 1
    assert table.at["flag", "missing_mean"] == pytest.approx(9.0)


def test_show_displays_saved_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass the saved file to IPython's display."""
    import IPython.display

    from gravity_trade.plotting import show

    (tmp_path / "figure.png").write_bytes(
        bytes.fromhex(
            "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
            "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
        )
    )
    shown: list[Any] = []
    monkeypatch.setattr(IPython.display, "display", shown.append)
    show("figure.png", tmp_path)
    assert len(shown) == 1 and shown[0].filename == str(tmp_path / "figure.png")


def test_concept_associations_cover_every_version(tmp_path: Path) -> None:
    """Compare every version of a concept and draw one panel per concept."""
    from gravity_trade import plotting
    from gravity_trade.eda import (
        CONCEPT_GROUPS,
        CONTINUOUS_CONCEPTS,
        FEATURE_DECISIONS,
        concept_associations,
    )

    rng = np.random.default_rng(0)
    n = 200
    columns = {name for group in CONCEPT_GROUPS.values() for name in group}
    study = pd.DataFrame(
        {name: rng.integers(0, 2, n).astype(float) for name in columns}
    )
    study["heg_d"] = np.where(study.heg_o.eq(1), 0.0, study.heg_d)
    study["col_dep_ever"] = study.heg_o + study.heg_d
    study["tradeflow_baci"] = np.exp(rng.normal(size=n) + 2 * study.col_dep_ever)
    numeric = {name for group in CONTINUOUS_CONCEPTS.values() for name in group}
    for name in numeric:
        study[name] = rng.uniform(100, 10_000, n)
    for name in CONTINUOUS_CONCEPTS["Distance"][2:]:
        study[name] = 1.1 * study.dist
    columns |= numeric

    matrices, summary = concept_associations(study)

    assert list(matrices) == [*CONTINUOUS_CONCEPTS, *CONCEPT_GROUPS]
    distance = matrices["Distance"]
    assert distance.attrs["measure"] == "Spearman"
    assert distance.at["dist", "distw_harmonic"] == 1
    assert distance.at["dist", "distcap"] < 0.5
    colonial = matrices["Colonial ties"]
    assert colonial.at["heg_o", "col_dep_ever"] > colonial.at["heg_o", "col45"]
    assert summary.loc[("Colonial ties", "col_dep_ever"), "decision"] == "drop"
    assert summary.loc[("Colonial ties", "col_dep_ever"), "log_trade_assoc"] > 0.5
    decisions = pd.Series({name: FEATURE_DECISIONS[name][1] for name in columns})
    plotting.concept_heatmaps(matrices, decisions, tmp_path)
    assert (tmp_path / "concept_associations.png").exists()


def test_concepts_cover_every_source_column() -> None:
    """Place every source column except the target in exactly one concept."""
    from gravity_trade.eda import (
        CONCEPT_GROUPS,
        CONTINUOUS_CONCEPTS,
        FEATURE_DECISIONS,
        TARGET,
        TARGET_VERSIONS,
        UNGROUPED,
    )

    groups = [*CONTINUOUS_CONCEPTS.values(), *CONCEPT_GROUPS.values()]
    names = [name for group in groups for name in group]
    names += [*UNGROUPED, *TARGET_VERSIONS]
    assert len(names) == len(set(names))
    assert set(names) == set(FEATURE_DECISIONS) - {TARGET}
    assert all(len(group) > 1 for group in groups)


def test_feature_decisions_follow_the_thresholds() -> None:
    """Report the first rule each column fails and reject inconsistent decisions."""
    from gravity_trade.eda import (
        COVERAGE,
        DEFINITION_FUTURE,
        LEAKAGE,
        PASSES,
        REDUNDANT,
        feature_decisions,
    )

    rng = np.random.default_rng(0)
    n = 400
    trade = np.exp(rng.normal(size=n))
    dist = np.exp(rng.normal(size=n))
    study = pd.DataFrame(
        {
            "tradeflow_baci": trade,
            "tradeflow_imf_o": rng.permutation(trade),
            "dist": dist,
            "distcap": dist * 1.01,
            "entry_cost_o": np.where(np.arange(n) < n // 2, np.nan, dist),
            "scaled_sci_2021": rng.normal(size=n),
            "contig": rng.integers(0, 2, n),
        }
    )

    rules = feature_decisions(study).rule

    assert rules["tradeflow_imf_o"] == LEAKAGE
    assert rules["distcap"] == REDUNDANT
    assert rules["entry_cost_o"] == COVERAGE
    assert rules["scaled_sci_2021"] == DEFINITION_FUTURE
    assert rules["dist"] == rules["contig"] == PASSES
    study["dist"] = np.where(np.arange(n) < n // 2, np.nan, dist)
    with pytest.raises(ValueError, match="dist"):
        feature_decisions(study)
