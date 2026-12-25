"""Regression tests for bugs found in the December 2026 review."""

import gzip
import os
import sys
import warnings

import numpy as np
import pytest
from astropy.io import fits

import rectifits
from conftest import write_rev
from rectifits import helpers
from rectifits.adapters import adapter_for
from rectifits.adapters.fits import FitsAdapter
from rectifits.cli import main
from rectifits.ops import Operations
from rectifits.revision import RevisionError, RevisionGraph

SET_A = 'revision = "r1"\ndown_revision = None\ndef upgrade(op):\n    op.set("A", 1)\n'


def op_on(cards, **kwargs):
    hdul = fits.HDUList([fits.PrimaryHDU(header=fits.Header([fits.Card(*c) for c in cards]))])
    return Operations(FitsAdapter.from_hdulist(hdul), revision="r1", **kwargs), hdul[0].header


def cards(header):
    return [(c.keyword, c.value, c.comment) for c in header.cards]


# -- undoing ------------------------------------------------------------------
@pytest.mark.parametrize("edit", [
    lambda op: op.delete("K"),
    lambda op: op.duplicate("K"),
    lambda op: op.duplicate("K", before="X"),
    lambda op: op.delete("illum_long_name"),
    lambda op: op.delete("COMMENT"),
    lambda op: op.delete_commentary("one"),
    lambda op: op.history("long " * 40),
    lambda op: (op.duplicate("X", before="Y"), op.delete("K"), op.delete_commentary("one"), op.set("NEW", 1)),
    lambda op: (op.rename("X", "K", duplicate_ok=True), op.delete("K")),
])
def test_undo_restores_every_card_in_place(edit):
    long = "a comment far too long to fit on this card next to its value, which FITS would cut"
    op, h = op_on([("K", 1, long), ("X", 2), ("K", 3), ("Y", 4), ("illum_long_name", 5), ("COMMENT", "one"),
                   ("Z", 6), ("COMMENT", "two"), ("HISTORY", "old")])
    before = cards(h)
    edit(op)
    assert cards(h) != before
    op.revert(op.changes)
    assert cards(h) == before


def test_undoing_a_rename_onto_a_duplicate_of_a_legacy_key():
    op, h = op_on([("SEQ", 1), ("NEW", 9), ("X", 0)], legacy=frozenset(["SEQ"]))
    before = cards(h)
    op.rename("SEQ", "NEW", duplicate_ok=True)
    assert h.count("NEW") == 2
    op.revert(op.changes)
    assert cards(h) == before


# -- broken cards ---------------------------------------------------------------
@pytest.fixture
def broken(tmp_path):
    p = tmp_path / "broken.fits"
    hdu = fits.PrimaryHDU()
    hdu.header["GOOD"] = (1, "fine")
    hdu.header["BAD"] = 1.5
    hdu.writeto(p)
    raw = p.read_bytes()
    i = raw.index(b"BAD     =")
    p.write_bytes(raw[:i] + b"BAD     = 1.2.3 x".ljust(80) + raw[i + 80:])
    return p


def test_a_broken_card_does_not_block_the_others(broken):
    with adapter_for(broken, writable=False) as a:
        op = Operations(a, revision="r1")
        assert op.get_comment("GOOD") == "fine"
        op.deprecate("GOOD")
        assert [d.key for d in op.deprecated()] == ["GOOD"]
        with pytest.raises(ValueError):
            op.duplicate("BAD")


def test_fits_verify_fix_repairs_and_undoes(broken):
    with adapter_for(broken, writable=False) as a:
        op = Operations(a, revision="r1")
        assert helpers.fits_verify_fix(op)
        assert "1.2.3" in op.get("BAD")
        (change,) = op.changes
        assert change.describe().startswith("~ BAD: <unparsable> -> ")
        op.revert(op.changes)
        assert a.get("GOOD", 0) == 1
        with pytest.raises(fits.VerifyError):
            a.get("BAD", 0)


# -- writing files -----------------------------------------------------------------
def test_gzipped_files_stay_gzipped(project):
    write_rev(project, "r1.py", SET_A)
    p = project / "data" / "z.fits.gz"
    data = np.arange(12).reshape(3, 4)
    fits.PrimaryHDU(data).writeto(p)
    assert main(["upgrade", "head", "data/z.fits.gz"]) == 0
    with gzip.open(p) as f:  # fails if it isn't gzip
        assert f.read(6) == b"SIMPLE"
    assert fits.getheader(p)["A"] == 1 and (fits.getdata(p) == data).all()


def test_permissions_are_kept(project):
    write_rev(project, "r1.py", SET_A)
    p = project / "data" / "a.fits"
    p.chmod(0o640)
    assert main(["upgrade", "head", "data/a.fits"]) == 0
    assert p.stat().st_mode & 0o777 == 0o640


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anything")
@pytest.mark.parametrize("name", ["a.fits", "x.h5"])
def test_read_only_files_are_refused(project, capsys, name):
    write_rev(project, "r1.py", SET_A)
    p = project / "data" / name
    if name.endswith(".h5"):
        h5py = pytest.importorskip("h5py")
        h5py.File(p, "w").close()
    p.chmod(0o444)
    before = p.read_bytes()
    assert main(["upgrade", "head", f"data/{name}"]) == 1
    assert "read-only" in capsys.readouterr().out and p.read_bytes() == before
    assert main(["upgrade", "head", f"data/{name}", "--copy-to", "out"]) == 0


def test_checksum_refreshed_after_raw_header_edit(project):
    write_rev(project, "r1.py", 'revision = "r1"\ndown_revision = None\n'
              'def upgrade(op):\n    op.adapter.header("SCI")["RAW"] = 5\n')
    assert main(["upgrade", "head", "data/b.fits"]) == 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with fits.open(project / "data" / "b.fits", checksum=True) as hdul:
            assert hdul["SCI"].header["RAW"] == 5


# -- stamps ------------------------------------------------------------------------
def test_stamping_in_the_sidecar_leaves_files_alone(project):
    write_rev(project, "r1.py", SET_A)
    toml = project / "rectifits.toml"
    toml.write_text(toml.read_text().replace('stamp = "both"', 'stamp = "sidecar"'))
    a, b = project / "data" / "a.fits", project / "data" / "b.fits"
    store = project / "object"
    b.rename(store)
    b.symlink_to(store)  # a locked git-annex file
    a.chmod(0o444)
    before = a.stat().st_ino, a.read_bytes(), store.read_bytes()
    assert main(["stamp", "r1"]) == 0
    assert (a.stat().st_ino, a.read_bytes(), store.read_bytes()) == before
    assert '"data/b.fits": "r1"' in (project / "rectifits-manifest.json").read_text()


def package(root, monkeypatch, name, init=""):
    versions = root / "lib" / name / "versions"
    versions.mkdir(parents=True)
    (versions.parent / "__init__.py").write_text(init)
    (versions / "r1.py").write_text(SET_A)
    monkeypatch.syspath_prepend(str(root / "lib"))


@pytest.mark.parametrize("mode", ["file", "sidecar", "both"])
def test_copy_of_an_unstamped_file_already_at_head(project, monkeypatch, mode):
    package(project, monkeypatch, "detecting_revs", 'def detect_start(adapter):\n    return "r1"\n')
    (project / "rectifits.toml").write_text(f'[rectifits]\npackage = "detecting_revs"\nstamp = "{mode}"\n')
    assert main(["upgrade", "head", "data/a.fits", "--copy-to", "out"]) == 0
    assert main(["upgrade", "head", "out/a.fits"]) == 0
    sys.modules.pop("detecting_revs", None)


# -- revisions, YAML, packages ------------------------------------------------------
def test_exact_revision_id_wins_over_longer_ones(project):
    v = project / "migrations" / "versions"
    write_rev(project, "r1.py", SET_A)
    write_rev(project, "r10.py", SET_A.replace('"r1"', '"r10"').replace("None", '"r1"'))
    g = RevisionGraph.from_directory(v)
    assert g.resolve("r1") == "r1" and g.resolve("r10") == "r10"


@pytest.mark.parametrize("body", [
    "upgrade:\n  - bogus: {a: 1}\n", "upgrade:\n  - rename: {from: A}\n", "upgrade:\n  - [x]\n",
    "upgrade: {rename: {from: A, to: B}}\n", "upgrade:\n  - rename: A\n", "upgrade: [\n",
    "upgrade:\n  - delete: {key: A, untit: SCI}\n", "upgrade:\n  - helper: {name: nope}\n",
    "upgrade: []\ndowngrade:\n  - set: {key: A}\n",
])
def test_malformed_yaml_is_reported(project, capsys, body):
    write_rev(project, "x.yaml", "revision: x\n" + body)
    with pytest.raises(RevisionError, match="x.yaml"):
        RevisionGraph.from_directory(project / "migrations" / "versions")
    assert main(["heads"]) == 1
    assert "error: x.yaml" in capsys.readouterr().err


@pytest.mark.parametrize("message", [
    "ends in a backslash \\", 'say "hi"', "it's", '"""', "C:\\new", "two\nlines", "{braces}", "???", "a: b # c"])
def test_any_message_makes_a_loadable_script(project, message):
    for flags in ([], ["--yaml"]):
        assert main(["revision", "-m", message, *flags]) == 0
    g = RevisionGraph.from_directory(project / "migrations" / "versions")
    assert [r.message for r in g.revs.values()] == [message] * 2


def test_package_is_not_taken_from_a_folder_of_the_same_name(project, monkeypatch):
    package(project, monkeypatch, "shadowed_revs")
    (project / "shadowed_revs").mkdir()
    (project / "rectifits.toml").write_text('[rectifits]\npackage = "shadowed_revs"\n')
    assert main(["upgrade", "head", "data/a.fits"]) == 0
    sys.modules.pop("shadowed_revs", None)


def test_missing_dependency_of_a_package_is_named(project, monkeypatch):
    package(project, monkeypatch, "needy_revs", "import module_that_is_not_there\n")
    with pytest.raises(ModuleNotFoundError, match="module_that_is_not_there"):
        rectifits.load("needy_revs")
    with pytest.raises(LookupError):
        rectifits.load("no_such_package")


# -- values --------------------------------------------------------------------------
def test_comment_of_an_unchanged_legacy_value():
    op, h = op_on([("SEQ", "15", "old")], legacy=frozenset(["SEQ"]))
    op.set("SEQ", "15", "new")
    assert cards(h)[-1] == ("SEQ", "15", "new")
    op.set("SEQ", 15)
    op.set("SEQ", "15", "")  # undoing a fix restores the original comment
    assert cards(h)[-1] == ("SEQ", "15", "new") and "FIX SEQ" not in h


@pytest.mark.parametrize("text, number", [
    ("nan", "nan"), ("inf", "inf"), ("-Infinity", "-Infinity"), ("1_000", "1_000"), ("1.5D3", 1500.0), (" 7", 7)])
def test_to_number(text, number):
    op, h = op_on([("K", text)])
    helpers.to_number(op, "K")
    assert h["K"] == number and type(h["K"]) is type(number)


@pytest.mark.parametrize("text, unit", [
    ("degrees", "deg"), ("seconds", "s"), ("counts", "count"), ("m", "m"), ("bananas", "bananas")])
def test_normalize_unit(text, unit):
    op, h = op_on([("BUNIT", text)])
    helpers.normalize_unit(op)
    assert h["BUNIT"] == unit


def test_hdf5_names_differing_only_in_case(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "x.h5", "w") as f:
        f.attrs["Gain"], f.attrs["gain"] = 1, 2
    with adapter_for(tmp_path / "x.h5", writable=True) as a:
        op = Operations(a, revision="r1")
        op.set_comment("gain", "mine")
        assert op.get_comment("Gain") == "" and op.get_comment("gain") == "mine"
        op.delete("gain")
        a.commit()
    with h5py.File(tmp_path / "x.h5") as f:
        assert dict(f.attrs) == {"Gain": 1}


def test_merging_base_is_refused(project, capsys):
    write_rev(project, "r1.yaml", "revision: r1\nupgrade: []\n")
    before = sorted((project / "migrations" / "versions").iterdir())
    assert main(["merge", "base", "r1"]) == 1
    assert "Cannot merge 'base'" in capsys.readouterr().err
    assert sorted((project / "migrations" / "versions").iterdir()) == before


def test_sidecar_stamp_needs_a_path(tmp_path):
    from rectifits.config import Config
    from rectifits.stamp import StampStore

    with pytest.raises(ValueError, match="sidecar"):
        StampStore(Config(root=tmp_path, versions=tmp_path, stamp="sidecar"))
