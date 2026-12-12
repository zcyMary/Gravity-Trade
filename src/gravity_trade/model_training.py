"""Split country pairs for exploration before fitting models."""

from hashlib import md5

import pandas as pd

SEED = 42
TEST_SIZE = 0.20


def split_pairs(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split directed observations by undirected pair, then check disjointness.

    Args:
        data: Prepared directed observations with a pair_id column.

    Returns:
        Training and holdout frames with disjoint undirected pair IDs.
    """
    threshold = int(TEST_SIZE * (1 << 128))
    unique = data.pair_id.unique()
    held_out = {
        pair: int.from_bytes(
            md5(f"{SEED}:{pair}".encode(), usedforsecurity=False).digest(), "big"
        )
        < threshold
        for pair in unique
    }
    is_test = data.pair_id.map(held_out)
    train, test = data.loc[~is_test], data.loc[is_test]
    if not set(train.pair_id).isdisjoint(test.pair_id):
        raise RuntimeError("Undirected pair leakage across the holdout.")
    return train, test
