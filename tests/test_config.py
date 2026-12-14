"""Validate the course-style Pydantic settings boundary."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gravity_trade.config import CONFIG, load_config


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("trials", "20"),
        ("typo", 20),
        ("threads", 0),
        ("threads", -1),
        ("min_child_weight", [0.0, 256.0]),
        ("min_child_weight", [256.0, 0.1]),
    ],
)
def test_config_rejects_invalid_tree_settings(
    tmp_path: Path, key: str, value: object
) -> None:
    """Reject a quoted trial count, invalid thread budget, and misspelled key."""
    settings = {**CONFIG, "lgbm": {**CONFIG["lgbm"], key: value}}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValidationError, match=key):
        load_config(path)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"years": [2020, 2020]}, "two modelled years"),
        ({"years": [1995]}, "years"),
        ({"future_start": 1996}, "future_start"),
        ({"future_start": 2021}, "future_start"),
    ],
)
def test_config_rejects_invalid_years(
    tmp_path: Path, changes: dict[str, object], message: str
) -> None:
    """Reject a year window without two modelled years or an outside future split."""
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({**CONFIG, **changes}), encoding="utf-8")
    with pytest.raises(ValidationError, match=message):
        load_config(path)
