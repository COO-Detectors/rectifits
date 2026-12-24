import sys
import textwrap

import numpy as np
import pytest
from astropy.io import fits

import rectifits
from rectifits.cli import main

from conftest import make_bad_fits, write_rev

REV1 = '''
revision = "r1"
down_revision = None
def upgrade(op):
    op.rename("DATEOBS", "DATE-OBS")
def downgrade(op):
    op.rename("DATE-OBS", "DATEOBS")
'''
REV2 = '''
revision = "r2"
down_revision = "r1"
def upgrade(op):
    op.rename("EXPTIM", "EXPTIME", unit="SCI")
    op.set("AIRMASS", float(op.get("AIRMASS")))
def downgrade(op):
    op.rename("EXPTIME", "EXPTIM", unit="SCI")
'''
BOOM = '''
revision = "r3"
down_revision = "r2"
def upgrade(op):
    op.set("NEWKEY", 1)
    op.delete("OBSERVER")
    raise RuntimeError("boom")
'''


@pytest.fixture
def versions(tmp_path):
    v = tmp_path / "versions"
    v.mkdir()
    (v / "r1.py").write_text(REV1)
    (v / "r2.py").write_text(REV2)
    return v


@pytest.fixture
def bad(tmp_path):
    return make_bad_fits(tmp_path / "bad.fits", checksum=True)


def test_upgrade_in_place_leaves_file_alone(versions, bad):
    before = bad.read_bytes()
    rf = rectifits.load(versions)
    with fits.open(bad) as hdul:
        cks = hdul["SCI"].header["CHECKSUM"]
        res = rf.upgrade(hdul)
        assert res.applied == ["r1", "r2"] and res.hdul is hdul
        assert hdul[0].header["DATE-OBS"] == "2024/03/05 12:30:00"
        assert "DATEOBS" not in hdul[0].header
        assert hdul["SCI"].header["EXPTIME"] == 30.0
        assert hdul[0].header["AIRMASS"] == 1.25
        assert hdul[0].header["RECTREV"] == "r2"
        # Checksums are deliberately left stale.
        assert hdul["SCI"].header["CHECKSUM"] == cks
        assert rf.current(hdul) == "r2"
        assert rf.upgrade(hdul).applied == []  # already at head
    assert bad.read_bytes() == before


def test_copy_keeps_original_headers(versions, bad):
    rf = rectifits.load(versions)
    with fits.open(bad) as hdul:
        res = rf.upgrade(hdul, copy=True)
        assert "DATEOBS" in hdul[0].header and "RECTREV" not in hdul[0].header
        assert res.hdul is not hdul
        assert res.hdul[0].header["DATE-OBS"] == "2024/03/05 12:30:00"
        np.testing.assert_array_equal(res.hdul["SCI"].data, hdul["SCI"].data)


def test_copy_with_compressed_hdu(versions, tmp_path):
    p = tmp_path / "comp.fits"
    sci = fits.CompImageHDU(np.arange(20, dtype="i4").reshape(4, 5), name="SCI")
    sci.header["EXPTIM"] = 5.0
    prim = fits.PrimaryHDU()
    prim.header["DATEOBS"] = "2024-01-01"
    prim.header["AIRMASS"] = "1.0"
    fits.HDUList([prim, sci]).writeto(p)
    rf = rectifits.load(versions)
    with fits.open(p) as hdul:
        res = rf.upgrade(hdul, copy=True)
        assert res.hdul["SCI"].header["EXPTIME"] == 5.0
        assert "EXPTIM" in hdul["SCI"].header
        np.testing.assert_array_equal(res.hdul["SCI"].data, hdul["SCI"].data)


def test_update_mode_refused(versions, bad):
    rf = rectifits.load(versions)
    before = bad.read_bytes()
    with fits.open(bad, mode="update") as hdul:
        with pytest.raises(rectifits.UnsafeModeError):
            rf.upgrade(hdul)
        rf.upgrade(hdul, copy=True)  # fine: the open list is untouched
    assert bad.read_bytes() == before


def test_failure_rolls_back(versions, bad):
    (versions / "r3.py").write_text(BOOM)
    rf = rectifits.load(versions)
    with fits.open(bad) as hdul:
        snapshot = [{c.keyword: (c.value, c.comment) for c in h.header.cards} for h in hdul]
        with pytest.raises(RuntimeError, match="boom"):
            rf.upgrade(hdul)
        after = [{c.keyword: (c.value, c.comment) for c in h.header.cards} for h in hdul]
    assert after == snapshot


def test_open_convenience_and_explicit_start(versions, bad):
    rf = rectifits.load(versions)
    with rf.open(bad) as hdul:
        assert hdul.rectifits.applied == ["r1", "r2"]
        assert hdul[0].header["RECTREV"] == "r2"
    # Pretend the file is already at r1 even though it is unstamped.
    with fits.open(bad) as hdul:
        hdul[0].header.rename_keyword("DATEOBS", "DATE-OBS")
        assert rf.upgrade(hdul, start="r1").applied == ["r2"]
    with pytest.raises(rectifits.UnsafeModeError):
        rf.open(bad, mode="update")


def test_downgrade_in_memory(versions, bad):
    rf = rectifits.load(versions)
    with fits.open(bad) as hdul:
        rf.upgrade(hdul)
        res = rf.downgrade(hdul, "base")
        assert res.applied == ["r2", "r1"]
        assert "DATEOBS" in hdul[0].header and "RECTREV" not in hdul[0].header


def test_hdulist_without_file(versions):
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(name="SCI")])
    hdul[0].header["DATEOBS"] = "x"
    hdul[0].header["AIRMASS"] = "2"
    hdul["SCI"].header["EXPTIM"] = 1.0
    assert rectifits.load(versions).upgrade(hdul).end == "r2"


def test_revision_package(tmp_path, bad, monkeypatch):
    """A package with detect_start and load_context, loaded by module name."""
    pkg = tmp_path / "pkgs" / "fake_revs"
    (pkg / "versions").mkdir(parents=True)
    (pkg / "__init__.py").write_text(textwrap.dedent('''
        STAMP_KEY = "FAKEREV"
        def detect_start(adapter):
            # files written by the "old writer" have DATEOBS: treat them as base
            return None if adapter.has("DATEOBS", 0) else "p1"
        def load_context(path):
            return {"observer": "from-context", "path": path}
    '''))
    (pkg / "versions" / "p1.py").write_text(
        'revision = "p1"\ndown_revision = None\n'
        'def upgrade(op):\n    op.rename("DATEOBS", "DATE-OBS")\n'
    )
    (pkg / "versions" / "p2.py").write_text(
        'revision = "p2"\ndown_revision = "p1"\n'
        'def upgrade(op):\n    op.set("OBSERVER", op.context["observer"])\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path / "pkgs"))
    rf = rectifits.load("fake_revs")
    assert rf.stamp_key == "FAKEREV"
    with fits.open(bad) as hdul:
        res = rf.upgrade(hdul)
        assert res.applied == ["p1", "p2"]
        assert hdul[0].header["OBSERVER"] == "from-context"
        assert hdul[0].header["FAKEREV"] == "p2"
    with fits.open(bad) as hdul:
        hdul[0].header.rename_keyword("DATEOBS", "DATE-OBS")  # looks like the newer writer
        assert rf.upgrade(hdul).applied == ["p2"]
        assert rf.upgrade(hdul, context={"observer": "explicit"}).applied == []
    sys.modules.pop("fake_revs", None)


def test_cli_with_package(tmp_path, monkeypatch):
    pkg = tmp_path / "pkgs" / "cli_revs"
    (pkg / "versions").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "versions" / "q1.py").write_text(
        'revision = "q1"\ndown_revision = None\ndef upgrade(op):\n    op.rename("DATEOBS", "DATE-OBS")\n'
    )
    monkeypatch.syspath_prepend(str(tmp_path / "pkgs"))
    proj = tmp_path / "proj"
    proj.mkdir()
    monkeypatch.chdir(proj)
    (proj / "rectifits.toml").write_text('[rectifits]\npackage = "cli_revs"\nfiles = ["*.fits"]\n')
    make_bad_fits(proj / "a.fits")
    assert main(["upgrade"]) == 0
    assert fits.getheader(proj / "a.fits")["RECTREV"] == "q1"
    assert main(["history"]) == 0
    sys.modules.pop("cli_revs", None)
