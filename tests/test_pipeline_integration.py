"""Exercise the preparation and modelling boundaries on a small in-memory panel."""

from itertools import permutations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from gravity_trade.data import COLUMNS
from gravity_trade.evaluation import score
from gravity_trade.model_training import source_revision, split_pairs
from gravity_trade.models import pipeline
from gravity_trade.preprocessing import (
    GLM_FEATURES,
    LGBM_FEATURES,
    clean,
    prediction_inputs,
    validate_prepared,
)


def test_cleaned_parquet_can_train_and_score_both_models(tmp_path: Path) -> None:
    """Carry a directed panel through Parquet, splitting, persistence and scoring."""
    rows = []
    for year in range(1995, 2002):
        for origin, destination in permutations(range(8), 2):
            row: dict[str, object] = dict.fromkeys(COLUMNS, 1.0)
            row.update(
                year=year,
                iso3_o=f"C{origin:02}",
                iso3_d=f"C{destination:02}",
                country_id_o=f"C{origin:02}",
                country_id_d=f"C{destination:02}",
                gdp_o=1000 + 125 * origin + year,
                gdp_d=1000 + 125 * destination + year,
                dist=100 + 75 * abs(origin - destination),
                tradeflow_baci=100 + 8 * origin + 3 * destination + year - 1995,
            )
            rows.append(row)
    prepared, _ = clean(pd.DataFrame(rows))
    path = tmp_path / "gravity.parquet"
    prepared.to_parquet(path, index=False)

    data = pd.read_parquet(path)
    validate_prepared(data)
    train, test = split_pairs(data)
    assert set(train.pair_id).isdisjoint(test.pair_id)
    assert len(train) + len(test) == len(data)

    models = {
        "GLM": pipeline("GLM", GLM_FEATURES, alpha=0.001, l1_ratio=0.7),
        "LGBM": pipeline("LGBM", LGBM_FEATURES, n_estimators=5, min_child_samples=5),
    }
    for index, (name, model) in enumerate(models.items()):
        model.fit(train, train.log_trade)
        prediction = model.predict(test)
        saved = tmp_path / f"model_{index}.joblib"
        joblib.dump(model, saved, compress=3)
        loaded = joblib.load(saved)
        np.testing.assert_array_equal(loaded.predict(test), prediction)
        np.testing.assert_array_equal(
            loaded.predict(prediction_inputs(test, name)), prediction
        )
        assert prediction.shape == (len(test),)
        assert np.isfinite(prediction).all()
        metrics = score(
            test.log_trade, prediction, actual_levels=test.tradeflow_baci.to_numpy()
        )
        assert np.isfinite(list(metrics.values())).all()
        assert metrics["mse"] >= 0


def test_source_revision_in_export(tmp_path: Path) -> None:
    """An unpacked export can identify its source without Git."""
    assert source_revision(tmp_path) == (None, None)
    (tmp_path / "SOURCE_REVISION").write_text("a" * 40 + "\n", encoding="utf-8")
    assert source_revision(tmp_path) == ("a" * 40, None)
