"""Validate archive checks independently of the CEPII server."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from gravity_trade import data


def test_reject_bad_checksum(tmp_path: Path) -> None:
    """Refuse to parse content that fails source integrity validation."""
    (tmp_path / data.RELEASE).write_bytes(b"bad archive")
    with pytest.raises(ValueError, match="checksum"):
        data.load_data(raw_dir=tmp_path)


def test_load_verified_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read requested years and only the expected schema from a verified ZIP."""
    records = pd.DataFrame({column: [1, 2] for column in data.COLUMNS})
    records["year"] = [1995, 2020]
    records["unused"] = [0, 0]
    archive = tmp_path / data.RELEASE
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("Gravity_V202211.csv", records.to_csv(index=False))
    monkeypatch.setattr(data, "SHA256", sha256(archive.read_bytes()).hexdigest())
    actual = data.load_data(years=(2020, 2020), raw_dir=tmp_path)
    assert actual.year.to_list() == [2020]
    assert set(actual) == set(data.COLUMNS)


def test_all_columns_are_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read every source column only when asked, and COLUMNS otherwise."""
    columns = [*data.COLUMNS, *data.MIRROR_COLUMNS, *data.DISTANCE_COLUMNS, "unused"]
    records = pd.DataFrame({column: [2020] for column in columns})
    archive = tmp_path / data.RELEASE
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("Gravity_V202211.csv", records.to_csv(index=False))
    monkeypatch.setattr(data, "SHA256", sha256(archive.read_bytes()).hexdigest())
    assert list(data.load_data(raw_dir=tmp_path, all_columns=True)) == columns
    assert set(data.load_data(raw_dir=tmp_path)) == set(data.COLUMNS)


@pytest.mark.parametrize(
    ("payload", "kept"), [(b"pinned archive", True), (b"tampered archive", False)]
)
def test_download_keeps_only_verified_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: bytes, kept: bool
) -> None:
    """Keep a download whose checksum matches and delete one that does not."""
    monkeypatch.setattr(data, "SHA256", sha256(b"pinned archive").hexdigest())
    monkeypatch.setattr(data, "urlopen", lambda url, timeout: BytesIO(payload))
    archive = tmp_path / "raw" / data.RELEASE
    if kept:
        data.download_archive(archive)
        assert archive.read_bytes() == payload
    else:
        with pytest.raises(ValueError, match="Invalid CEPII download"):
            data.download_archive(archive)
        assert not archive.exists()
    assert not archive.with_suffix(".part").exists()


def test_interrupted_download_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Delete the partial file when the connection fails mid-download."""

    def fail(url: str, timeout: float) -> BytesIO:
        raise TimeoutError("server did not answer")

    monkeypatch.setattr(data, "urlopen", fail)
    archive = tmp_path / data.RELEASE
    with pytest.raises(TimeoutError):
        data.download_archive(archive)
    assert not archive.exists()
    assert not archive.with_suffix(".part").exists()
