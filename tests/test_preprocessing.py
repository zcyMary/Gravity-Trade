"""Test the cleaning contract on a two-country panel."""

import math
import re
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from gravity_trade.data import COLUMNS
from gravity_trade.preprocessing import (
    COUNTRY_EFFECTS,
    FEATURES,
    GLM_FEATURES,
    LEGAL_ORIGINS,
    TARGET_YEARS,
    clean,
    prediction_inputs,
    validate_training_data,
)


def test_exact_lags_and_symmetric_group() -> None:
    """Exclude missing calendar lags and group both directions together."""
    rows = []
    for year in (1995, 1996, 1998):
        for origin, dest in (("AAA", "BBB"), ("BBB", "AAA")):
            row: dict[str, object] = dict.fromkeys(COLUMNS, 1.0)
            row.update(
                year=year,
                iso3_o=origin,
                iso3_d=dest,
                country_id_o=origin,
                country_id_d=dest,
                tradeflow_baci=year,
                gdp_o=year,
                gdp_d=year,
            )
            rows.append(row)
    data, audit = clean(pd.DataFrame(rows))
    assert audit["positive_baci"] == 4
    assert len(data) == 2
    assert data.pair_id.unique().tolist() == ["AAA|BBB"]
    assert data.log_gdp_o_lag.apply(math.exp).tolist() == pytest.approx([1995, 1995])
    assert "tradeflow_baci" not in FEATURES


def test_prepared_data_respects_validation_contract() -> None:
    """Accept the clean panel and reject invalid targets or duplicate directed keys."""
    from gravity_trade.model_training import split_pairs
    from gravity_trade.preprocessing import validate_prepared

    rows = []
    for year in (1995, 1996, 2020, 2021):
        for origin, destination in (
            ("AAA", "BBB"),
            ("BBB", "AAA"),
            ("AAA", "CCC"),
            ("CCC", "AAA"),
            ("AAA", "AAA"),
        ):
            row: dict[str, object] = dict.fromkeys(COLUMNS, 1.0)
            row.update(
                year=year,
                iso3_o=origin,
                iso3_d=destination,
                country_id_o=origin,
                country_id_d=destination,
                tradeflow_baci=20.0,
            )
            rows.append(row)
    data, _ = clean(pd.DataFrame(rows))
    validate_prepared(data)
    assert data.year.between(1996, 2020).all()
    assert data.log_trade.notna().all()
    assert data.iso3_o.ne(data.iso3_d).all()
    train, holdout = split_pairs(data)
    assert set(train.pair_id).isdisjoint(holdout.pair_id)
    with pytest.raises(ValueError, match="finite trade"):
        validate_prepared(data.assign(log_trade=float("nan")))
    with pytest.raises(ValueError, match="log_trade must equal"):
        validate_prepared(data.assign(log_trade=data.log_trade + 1))
    with pytest.raises(ValueError, match="duplicate directed country-pair years"):
        validate_prepared(pd.concat([data, data.iloc[[0]]], ignore_index=True))


def prediction_rows() -> pd.DataFrame:
    """Return two valid prediction rows plus the target and a raw trade value."""
    rows = pd.DataFrame({name: [1.0, 2.0] for name in FEATURES})
    rows[LEGAL_ORIGINS] = "fr"
    return rows.assign(
        year=[2019, 2020],
        iso3_o=["AAA", "BBB"],
        iso3_d=["BBB", "AAA"],
        log_trade=[3.0, 4.0],
        tradeflow_baci=[20.0, 55.0],
    )


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [("GLM", GLM_FEATURES), ("LGBM", [*FEATURES, *COUNTRY_EFFECTS])],
)
def test_prediction_inputs_keep_only_model_columns(
    model_name: str, expected: list[str]
) -> None:
    """Return the columns each saved model reads and drop the target columns."""
    inputs = prediction_inputs(prediction_rows(), model_name)
    assert inputs.columns.tolist() == expected
    assert len(inputs) == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: rows.drop(columns="log_dist"), "needs columns"),
        (lambda rows: rows.assign(iso3_o=[1, 2]), "wrong type"),
        (lambda rows: rows.assign(log_gdp_o_lag=["1", "2"]), "wrong type"),
        (lambda rows: rows.assign(year=[2019.0, 2020.0]), "wrong type"),
        (lambda rows: rows.assign(log_dist=[1.0, np.inf]), "infinite"),
        (lambda rows: rows.assign(log_gdp_d_lag=[1.0, np.nan]), "must not be missing"),
    ],
)
@pytest.mark.parametrize("model_name", ["GLM", "LGBM"])
def test_prediction_inputs_reject_invalid_rows(
    change: Callable[[pd.DataFrame], pd.DataFrame], message: str, model_name: str
) -> None:
    """Name the problem columns instead of letting the pipeline fail later."""
    with pytest.raises(ValueError, match=message):
        prediction_inputs(change(prediction_rows()), model_name)


def test_prediction_inputs_allow_imputed_gaps_and_reject_unknown_models() -> None:
    """Keep gaps the pipelines impute, and accept only the two saved models."""
    rows = prediction_rows().assign(diplo_disagreement=[np.nan, 1.0])
    assert prediction_inputs(rows, "LGBM").diplo_disagreement.isna().sum() == 1
    with pytest.raises(ValueError, match="Unknown saved model"):
        prediction_inputs(rows, "PPML")


def training_panel(years: range) -> pd.DataFrame:
    """Return one valid directed pair observed in each of the given years."""
    return pd.DataFrame(
        {
            "year": list(years),
            "iso3_o": "AAA",
            "iso3_d": "BBB",
            "pair_id": "AAA|BBB",
            "tradeflow_baci": 20.0,
            "log_trade": math.log(20.0),
        }
    )


@pytest.mark.parametrize(
    ("first", "last", "message"),
    [
        (TARGET_YEARS[0], TARGET_YEARS[1], None),
        (TARGET_YEARS[0], TARGET_YEARS[1] - 5, "Run `pixi run --locked prepare`"),
        (TARGET_YEARS[0] + 1, TARGET_YEARS[1], "Run `pixi run --locked prepare`"),
        (TARGET_YEARS[0], TARGET_YEARS[1] + 1, "Invalid prepared trade amount or year"),
    ],
)
def test_training_data_must_cover_configured_years(
    first: int, last: int, message: str | None
) -> None:
    """Stop training when the prepared file and config.yaml disagree on years."""
    data = training_panel(range(first, last + 1))
    if message is None:
        validate_training_data(data)
    else:
        with pytest.raises(ValueError, match=re.escape(message)):
            validate_training_data(data)
