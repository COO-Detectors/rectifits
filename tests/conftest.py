from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from rectifits.cli import main


def make_bad_fits(path: Path, checksum: bool = False) -> Path:
    """A small FITS file with the kinds of mistakes rectifits is meant to fix."""
    primary = fits.PrimaryHDU()
    h = primary.header
    h["DATEOBS"] = ("2024/03/05 12:30:00", "wrong key name and date format")
    h["AIRMASS"] = ("1.25", "number stored as a string")
    h["OBSERVER"] = "  someone  "
    sci = fits.ImageHDU(np.arange(12, dtype="f4").reshape(3, 4), name="SCI")
    sci.header["EXPTIM"] = (30.0, "exposure time [s]")
    sci.header["BUNIT"] = "counts"
    hdul = fits.HDUList([primary, sci])
    if checksum:
        hdul.writeto(path, checksum=True)
    else:
        hdul.writeto(path)
    return path


@pytest.fixture
def project(tmp_path, monkeypatch):
    """An initialised rectifits project with two bad FITS files."""
    monkeypatch.chdir(tmp_path)
    assert main(["init", "--stamp", "both"]) == 0
    (tmp_path / "data").mkdir()
    make_bad_fits(tmp_path / "data" / "a.fits")
    make_bad_fits(tmp_path / "data" / "b.fits", checksum=True)
    return tmp_path


def write_rev(project: Path, name: str, body: str) -> Path:
    p = project / "migrations" / "versions" / name
    p.write_text(body)
    return p
