"""Test pair-year matching and descriptive group contrasts."""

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


def test_rta_blank_with_agreement_is_distinct() -> None:
    """Use the WTO indicator to distinguish two meanings of a blank type."""
    from gravity_trade.eda import category_effects

    frame = pd.DataFrame(
        {
            "contig": [0, 0, 1],
            "col45": [1, 0, 0],
            "comrelig": [0, 0.5, 1],
            "sibling_ever": [0, 1, 1],
            "comleg_posttrans": [0, 1, 0],
            "comlang_off": [0, 1, 1],
            "fta_wto": [0, 1, 1],
            "rta_type": ["none", "none", "4.0"],
            "log_trade": [2.0, 4.0, 6.0],
        }
    )
    binary, rta = category_effects(frame)
    assert binary.contrast.is_monotonic_increasing
    assert "comrelig" not in set(binary.feature)
    assert {"col45", "sibling_ever", "comleg_posttrans"} <= set(binary.feature)
    assert rta.at["No agreement", "size"] == 1
    assert rta.at["Agreement type unrecorded", "contrast"] == 2
    assert rta.at["Free trade agreement", "contrast"] == 4


def test_gdp_coverage_loss_counts_missing_exporter() -> None:
    """Attribute a flow removed for missing exporter GDP to that economy."""
    from gravity_trade.data import COLUMNS
    from gravity_trade.eda import gdp_coverage_loss

    rows = []
    for year in (1995, 1996):
        for origin, dest in (("AAA", "BBB"), ("BBB", "AAA"), ("CCC", "AAA")):
            row = dict.fromkeys(COLUMNS, 1.0)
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
