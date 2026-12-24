import numpy as np
import pytest

from rectifits import helpers
from rectifits.adapters import adapter_for
from rectifits.helpers import _iso_date
from rectifits.ops import Operations

from conftest import make_bad_fits


@pytest.mark.parametrize(
    "raw,iso",
    [
        ("05/03/98", "1998-03-05"),
        ("05/03/24", "2024-03-05"),
        ("2024/03/05", "2024-03-05"),
        ("2024-03-05 12:30:00.5", "2024-03-05T12:30:00.5"),
        ("2024-03-05T12:30:00Z", "2024-03-05T12:30:00"),
        ("2024-03-05T12:30:00", "2024-03-05T12:30:00"),
    ],
)
def test_iso_date(raw, iso):
    assert _iso_date(raw) == iso


def test_helpers_on_fits(tmp_path):
    p = make_bad_fits(tmp_path / "x.fits")
    with adapter_for(p, writable=False) as a:
        op = Operations(a)
        assert helpers.to_number(op, "AIRMASS")
        assert op.get("AIRMASS") == 1.25
        assert helpers.normalize_unit(op, "BUNIT", unit="SCI") in (True, False)
        assert helpers.rename_many(op, {"DATEOBS": "DATE-OBS", "MISSING": "X"}) == 1
        assert [c.new_key for c in op.changes if c.action == "rename"] == ["DATE-OBS"]


def test_revert_restores_header(tmp_path):
    p = make_bad_fits(tmp_path / "x.fits")
    with adapter_for(p, writable=False) as a:
        before = {k: a.get(k, 0) for k in a.keys(0)}
        op = Operations(a)
        op.rename("DATEOBS", "DATE-OBS")
        op.set("NEW", 3, "new key")
        op.delete("OBSERVER")
        op.revert(list(op.changes))
        assert {k: a.get(k, 0) for k in a.keys(0)} == before


def test_hdf5_adapter(tmp_path):
    h5py = pytest.importorskip("h5py")
    p = tmp_path / "x.h5"
    with h5py.File(p, "w") as f:
        f.attrs["telescop"] = "T1"
        d = f.create_dataset("entry/data", data=np.arange(3))
        d.attrs["units"] = "counts"

    # Dry run: nothing written.
    with adapter_for(p, writable=False) as a:
        op = Operations(a)
        op.rename("telescop", "TELESCOP")
        op.set("units", "ct", unit="/entry/data")
        assert op.get("TELESCOP") == "T1"
    with h5py.File(p) as f:
        assert "telescop" in f.attrs

    with adapter_for(p, writable=True) as a:
        op = Operations(a)
        op.rename("telescop", "TELESCOP")
        op.set("units", "ct", unit="/entry/data")
        a.write_stamp("r1")
        a.commit()
    with h5py.File(p) as f:
        assert f.attrs["TELESCOP"] == "T1" and "telescop" not in f.attrs
        assert f["entry/data"].attrs["units"] == "ct"
        assert f.attrs["rectifits_revision"] == "r1"


def test_to_bool_and_commentary_ops(tmp_path):
    import re

    p = make_bad_fits(tmp_path / "x.fits")
    with adapter_for(p, writable=False) as a:
        h = a.header(0)
        h["DARK"] = "False"
        h["FLAG"] = "maybe"
        h.add_comment("MARK BEGIN")
        h.add_comment("keep me")
        h.add_comment("MARK END")
        snapshot = [(c.keyword, c.value) for c in h.cards]

        op = Operations(a)
        assert helpers.to_bool(op, "DARK") and op.get("DARK") is False
        assert not helpers.to_bool(op, "FLAG")
        assert op.delete_commentary(re.compile(r"^MARK (BEGIN|END)$")) == 2
        assert op.commentary() == ["keep me"]
        op.history("fixed by test")
        assert op.commentary("HISTORY") == ["fixed by test"]
        assert [c.describe() for c in op.changes][-1] == "+ HISTORY fixed by test"

        op.revert(list(op.changes))
        assert sorted(map(str, ((c.keyword, c.value) for c in h.cards))) == sorted(map(str, snapshot))


def test_rename_keeps_position_case_and_duplicates(tmp_path):
    p = make_bad_fits(tmp_path / "x.fits")
    with adapter_for(p, writable=False) as a:
        h = a.header(0)
        h["ILLUM"] = ("True", "image metadata")
        h.append(("backbias_volts", "0.0"))
        h.append(("ILLUM", 1))
        h.append(("SCISTART", 0))
        before = [(c.keyword, c.value, c.comment) for c in h.cards]
        op = Operations(a)

        assert op.get_all("ILLUM") == ["True", 1]
        assert op.rename("ILLUM", "ARC illum", nth=-1)
        assert op.rename("SCISTART", "ARC SciStart")
        assert op.rename("backbias_volts", "BACKBIAS_VOLTS")      # case change only
        assert op.rename("DATEOBS", "DATE-OBS")
        kw = [c.keyword for c in h.cards]
        # positions kept, case kept, the first ILLUM untouched
        assert kw.index("ARC illum") == [k for k, _, _ in before].index("ILLUM", kw.index("ILLUM") + 1)
        assert "ARC SciStart" in kw and "BACKBIAS_VOLTS" in kw and "backbias_volts" not in kw
        assert h.cards[kw.index("ILLUM")].value == "True"
        assert "HIERARCH ARC illum = 1" in h.cards[kw.index("ARC illum")].image
        assert [c.describe() for c in op.changes][0] == "> ILLUM (occurrence 1) -> ARC illum"

        op.revert(list(op.changes))
        assert [(c.keyword, c.value, c.comment) for c in h.cards] == before   # exact, including order

        # renaming onto an existing name needs overwrite or duplicate_ok
        with pytest.raises(KeyError):
            op.rename("SCISTART", "OBSERVER")
        assert not op.rename("NOPE", "X")
