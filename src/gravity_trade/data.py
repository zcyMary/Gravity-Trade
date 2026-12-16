"""Read the pinned CEPII Gravity release without extracting its full CSV."""

from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from gravity_trade.config import CONFIG
from gravity_trade.paths import RAW

RELEASE = "Gravity_csv_V202211.zip"
URL = "https://www.cepii.fr/DATA_DOWNLOAD/gravity/data/" + RELEASE
SHA256 = "7ffea0510a536587f2f9295bbafef4a312a36b366acc256eb6d9770fe35e44b1"
# Seconds to wait for the CEPII server before the download fails.
DOWNLOAD_TIMEOUT = 60
# Rows read from the CEPII CSV at a time, which bounds peak memory.
CSV_CHUNK_ROWS = 200_000
# Calendar years read from the archive (config.yaml); the first supplies lags.
FIRST_YEAR, LAST_YEAR = CONFIG["years"]
SIDES = ("o", "d")
MACRO = ("gdp", "pop", "gdpcap")
GEOGRAPHY = [
    "contig",
    "comlang_off",
    "comlang_ethno",
    "comcol",
    "col45",
    "col_dep",
    "heg_o",
    "heg_d",
    "sibling_ever",
    "sibling",
    "comrelig",
    "comleg_posttrans",
    "comleg_pretrans",
]
POLICY = [
    "fta_wto",
    "diplo_disagreement",
    *[f"{item}_{side}" for side in SIDES for item in ("gatt", "wto", "eu")],
]
MIRROR_COLUMNS = [
    "tradeflow_comtrade_o",
    "tradeflow_comtrade_d",
    "tradeflow_imf_o",
    "tradeflow_imf_d",
]
DISTANCE_COLUMNS = [
    "distcap",
    "distw_harmonic",
    "distw_arithmetic",
    "distw_harmonic_jh",
    "distw_arithmetic_jh",
]
COLUMNS = [
    "year",
    "tradeflow_baci",
    "dist",
    *GEOGRAPHY,
    *POLICY,
    *[
        f"{item}_{side}"
        for side in SIDES
        for item in (
            "iso3",
            "country_id",
            "country_exists",
            "gmt_offset_2020",
            "legal_new",
            "legal_old",
            *MACRO,
        )
    ],
]


def download_archive(archive: Path) -> None:
    """Download the pinned CEPII archive and keep it only if its checksum matches.

    The file is written to a temporary .part file first. If the download stops
    or the checksum differs, the partial file is deleted, so a later run starts
    again from a clean state.

    Args:
        archive: Destination path of the verified ZIP.

    Returns:
        None.
    """
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_suffix(".part")
    try:
        with (
            urlopen(URL, timeout=DOWNLOAD_TIMEOUT) as response,
            partial.open("wb") as stream,
        ):
            copyfileobj(response, stream)
        with partial.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError(f"Invalid CEPII download from {URL}")
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(archive)


def load_data(
    years: tuple[int, int] = (FIRST_YEAR, LAST_YEAR),
    raw_dir: Path = RAW,
    force_download: bool = False,
    *,
    all_columns: bool = False,
) -> pd.DataFrame:
    """Return raw CEPII observations for the inclusive year interval.

    years supplies the first and last calendar years.
    raw_dir contains the versioned ZIP.
    force_download refreshes it after validating the replacement.
    By default only COLUMNS are read; all_columns reads every source column,
    so exploratory analysis can start before any column is chosen.
    A checksum mismatch raises ValueError.

    Args:
        years: Inclusive first and last extraction years.
        raw_dir: Directory that holds the pinned CEPII archive.
        force_download: Redownload and verify the archive before using it.
        all_columns: Read every source column instead of COLUMNS when true.

    Returns:
        A DataFrame of CEPII columns within the inclusive year interval.
    """
    archive = raw_dir / RELEASE
    if force_download or not archive.exists():
        download_archive(archive)
    with archive.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError(f"Invalid CEPII checksum. Replace {archive}.")
    with ZipFile(archive) as zipped, zipped.open("Gravity_V202211.csv") as stream:
        chunks = pd.read_csv(
            stream,
            usecols=None if all_columns else COLUMNS,
            chunksize=CSV_CHUNK_ROWS,
            low_memory=False,
        )
        return pd.concat(
            [chunk.loc[chunk.year.between(*years)] for chunk in chunks],
            ignore_index=True,
        )
