"""Verify fold-specific remoteness and sklearn transformer behavior."""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from gravity_trade.feature_engineering import RemotenessTransformer


@pytest.fixture
def links() -> pd.DataFrame:
    """Create links whose partner GDPs are 1 and 3."""
    return pd.DataFrame(
        {
            "iso3_o": ["AAA", "AAA"],
            "iso3_d": ["BBB", "CCC"],
            "year": [2020, 2020],
            "log_dist": [2.0, 4.0],
            "log_gdp_o_lag": [0.0, 0.0],
            "log_gdp_d_lag": [0.0, np.log(3)],
        }
    )


@pytest.mark.parametrize(
    ("country", "expected"), [("AAA", 3.5), ("BBB", 2), ("CCC", 4), ("ZZZ", 3.5)]
)
def test_mapping(links: pd.DataFrame, country: str, expected: float) -> None:
    """Check weighted averages, column order and the unseen-country fallback."""
    transformer = RemotenessTransformer().fit(links)
    result = transformer.transform(links.iloc[:, ::-1].assign(iso3_o=country))
    assert len(result) == len(links)
    assert result.remoteness_o.to_numpy() == pytest.approx([expected] * len(links))


BASE = {"AAA": 3.5, "BBB": 2.0, "CCC": 4.0}


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        # BBB -> AAA repeats the AAA-BBB link seen from the other side.
        (("BBB", "AAA", 2.0, 0.0, 0.0), BASE),
        # A missing partner GDP drops only the direction that needs it.
        (("AAA", "DDD", 10.0, 0.0, np.nan), {**BASE, "DDD": 10.0}),
        # A missing distance drops the link in both directions.
        (("AAA", "EEE", np.nan, 0.0, 0.0), BASE),
    ],
    ids=["reverse-duplicate", "missing-gdp", "missing-distance"],
)
def test_link_cleaning(
    links: pd.DataFrame,
    extra: tuple[str, str, float, float, float],
    expected: dict[str, float],
) -> None:
    """Count each link once and ignore links with missing inputs."""
    row = pd.DataFrame(
        [extra],
        columns=["iso3_o", "iso3_d", "log_dist", "log_gdp_o_lag", "log_gdp_d_lag"],
    ).assign(year=2020)
    data = pd.concat([links, row], ignore_index=True)
    mapping = RemotenessTransformer().fit(data).mapping_
    assert mapping.to_dict() == pytest.approx(expected)


def test_train_only(links: pd.DataFrame) -> None:
    """Changing prediction rows leaves the training mapping intact."""
    transformer = RemotenessTransformer().fit(links)
    shifted = links.assign(log_dist=links.log_dist + 1)
    assert transformer.transform(shifted).remoteness_o.iloc[0] == pytest.approx(3.5)
    assert transformer.fit(shifted).transform(links).remoteness_o.iloc[
        0
    ] == pytest.approx(4.5)


def test_requires_fit(links: pd.DataFrame) -> None:
    """Reject calls before fit."""
    with pytest.raises(NotFittedError):
        RemotenessTransformer().transform(links)
