import json

import numpy as np
import pytest
from astropy.io import fits

from rectifits.cli import main
from rectifits.config import load_config
from rectifits.revision import RevisionError, RevisionGraph

from conftest import write_rev

REV1 = '''
from rectifits import helpers
revision = "aaaa00000001"
down_revision = None
message = "fix dates"

def upgrade(op):
    op.rename("DATEOBS", "DATE-OBS")
    helpers.normalize_date(op, "DATE-OBS")
    helpers.to_number(op, "AIRMASS")
    helpers.strip_strings(op, keys=["OBSERVER"])

def downgrade(op):
    op.set("AIRMASS", "1.25")
    op.set("OBSERVER", "  someone  ")
    op.set("DATE-OBS", "2024/03/05 12:30:00")
    op.rename("DATE-OBS", "DATEOBS")
'''

REV2_YAML = '''
revision: bbbb00000002
down_revision: aaaa00000001
message: rename EXPTIM
upgrade:
  - rename: {from: EXPTIM, to: EXPTIME, unit: SCI}
  - move: {key: BUNIT, from: SCI, to: 0}
'''


def hdr(path, unit=0):
    with fits.open(path) as h:
        return h[unit].header.copy()


def test_upgrade_downgrade_roundtrip(project):
    write_rev(project, "aaaa_fix_dates.py", REV1)
    write_rev(project, "bbbb_exptime.yaml", REV2_YAML)
    a = project / "data" / "a.fits"
    original_data = fits.getdata(a, 1).copy()

    assert main(["upgrade"]) == 0
    h0, h1 = hdr(a), hdr(a, "SCI")
    assert h0["DATE-OBS"] == "2024-03-05T12:30:00"
    assert "DATEOBS" not in h0
    assert h0["AIRMASS"] == 1.25
    assert h0["OBSERVER"] == "someone"
    assert h0["RECTREV"] == "bbbb00000002"
    assert h1["EXPTIME"] == 30.0 and h1.comments["EXPTIME"] == "exposure time [s]"
    assert h0["BUNIT"] == "counts" and "BUNIT" not in h1
    np.testing.assert_array_equal(fits.getdata(a, 1), original_data)

    manifest = json.loads((project / "rectifits-manifest.json").read_text())
    assert manifest["data/a.fits"] == "bbbb00000002"

    # Running again is a no-op.
    assert main(["upgrade"]) == 0
    assert hdr(a)["RECTREV"] == "bbbb00000002"

    assert main(["downgrade", "base"]) == 0
    h0, h1 = hdr(a), hdr(a, "SCI")
    assert h0["DATEOBS"] == "2024/03/05 12:30:00"
    assert "RECTREV" not in h0
    assert "EXPTIM" in h1 and "BUNIT" in h1
    assert "data/a.fits" not in json.loads((project / "rectifits-manifest.json").read_text())


def test_dry_run_writes_nothing(project, capsys):
    write_rev(project, "aaaa_fix_dates.py", REV1)
    a = project / "data" / "a.fits"
    before = a.read_bytes()
    assert main(["upgrade", "--dry-run"]) == 0
    assert a.read_bytes() == before
    out = capsys.readouterr().out
    assert "DATE-OBS" in out and "would move" in out


def test_checksums_refreshed(project):
    write_rev(project, "aaaa_fix_dates.py", REV1)
    assert main(["upgrade"]) == 0
    with fits.open(project / "data" / "b.fits", checksum=True) as h:
        # astropy warns (and leaves _checksum_valid False) on a mismatch
        assert all(getattr(x, "_checksum_valid", True) for x in h)
        assert "CHECKSUM" in h[0].header


def test_failed_revision_leaves_file_untouched(project):
    write_rev(project, "aaaa_fix_dates.py", REV1)
    write_rev(project, "cccc_boom.py", '''
revision = "cccc00000003"
down_revision = "aaaa00000001"
def upgrade(op):
    op.set("NEWKEY", 1)
    raise RuntimeError("boom")
''')
    a = project / "data" / "a.fits"
    before = a.read_bytes()
    assert main(["upgrade"]) == 1
    assert a.read_bytes() == before


def test_protected_keywords(project):
    write_rev(project, "aaaa_bad.py", '''
revision = "aaaa00000001"
down_revision = None
def upgrade(op):
    op.set("NAXIS1", 99, unit=1)
''')
    assert main(["upgrade"]) == 1
    assert hdr(project / "data" / "a.fits", 1)["NAXIS1"] == 4


def test_stamp_mismatch_detected(project):
    write_rev(project, "aaaa_fix_dates.py", REV1)
    assert main(["upgrade"]) == 0
    # Tamper with the in-file stamp only.
    with fits.open(project / "data" / "a.fits", mode="update") as h:
        del h[0].header["RECTREV"]
    assert main(["upgrade", "data/a.fits"]) == 1


def test_mixed_revisions_upgrade_independently(project):
    write_rev(project, "aaaa_fix_dates.py", REV1)
    assert main(["upgrade", "data/a.fits"]) == 0
    write_rev(project, "bbbb_exptime.yaml", REV2_YAML)
    assert main(["upgrade"]) == 0
    for f in ("a.fits", "b.fits"):
        h0 = hdr(project / "data" / f)
        assert h0["RECTREV"] == "bbbb00000002"
        assert h0["DATE-OBS"] == "2024-03-05T12:30:00"


def test_branch_and_merge(project):
    v = project / "migrations" / "versions"
    write_rev(project, "r1.py", 'revision="r1"\ndown_revision=None\ndef upgrade(op): op.set("A", 1)\n')
    write_rev(project, "r2.py", 'revision="r2"\ndown_revision="r1"\ndef upgrade(op): op.set("B", 2)\n')
    write_rev(project, "r3.py", 'revision="r3"\ndown_revision="r1"\ndef upgrade(op): op.set("C", 3)\n')
    g = RevisionGraph.from_directory(v)
    assert sorted(g.heads) == ["r2", "r3"]
    with pytest.raises(RevisionError):
        g.resolve("head")
    assert main(["merge"]) == 0
    g = RevisionGraph.from_directory(v)
    (head,) = g.heads
    assert [r.id for r in g.upgrade_path(None, head)][:1] == ["r1"]
    assert main(["upgrade"]) == 0
    h0 = hdr(project / "data" / "a.fits")
    assert (h0["A"], h0["B"], h0["C"]) == (1, 2, 3)


def test_cli_revision_creates_scripts(project):
    assert main(["revision", "-m", "first"]) == 0
    assert main(["revision", "-m", "second", "--yaml"]) == 0
    cfg = load_config()
    g = RevisionGraph.from_directory(cfg.versions)
    assert len(g.revs) == 2 and len(g.heads) == 1
    assert main(["upgrade", "--dry-run"]) == 0


def test_symlinked_files_keep_their_name_and_are_not_written(project, capsys):
    """git-annex keeps content behind symlinks: report the link's name, never write through it."""
    write_rev(project, "aaaa_fix_dates.py", REV1)
    store = project / "store"
    store.mkdir()
    target = store / "MD5E-s123--abc.fits"
    (project / "data" / "a.fits").rename(target)
    (project / "data" / "a.fits").symlink_to(target)
    before = target.read_bytes()

    assert main(["upgrade", "--dry-run", "data/a.fits"]) == 0
    out = capsys.readouterr().out
    assert "a.fits" in out and "MD5E" not in out

    assert main(["upgrade", "data/a.fits"]) == 1
    assert "symlink" in capsys.readouterr().out
    assert target.read_bytes() == before
    assert (project / "data" / "a.fits").is_symlink()


def test_scaled_compressed_images_can_be_written(project):
    """BZERO-scaled (unsigned) data, plain and tile-compressed: astropy can't write these
    memory-mapped, so writable files are opened without memmap. Data must survive."""
    raw = np.arange(40, dtype="u4").reshape(5, 8) + 3_000_000_000
    path = project / "data" / "scaled.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(raw, name="U32"),
                  fits.CompImageHDU(raw, name="CMP")]).writeto(path)
    write_rev(project, "r1.py", 'revision = "r1"\ndown_revision = None\n'
              'def upgrade(op):\n    op.set("FIXED", True)\n'
              'def downgrade(op):\n    op.delete("FIXED")\n')
    assert main(["upgrade", "head", "data/scaled.fits"]) == 0
    with fits.open(path) as hdul:
        assert hdul[0].header["FIXED"] is True
        assert (hdul["U32"].data == raw).all() and (hdul["CMP"].data == raw).all()


def test_failed_write_leaves_sidecar_alone(project, monkeypatch):
    """The sidecar must never claim a revision the file didn't get."""
    from rectifits.adapters.fits import FitsAdapter

    write_rev(project, "r1.py", 'revision = "r1"\ndown_revision = None\n'
              'def upgrade(op):\n    op.set("FIXED", True)\n'
              'def downgrade(op):\n    op.delete("FIXED")\n')

    def boom(self):
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(FitsAdapter, "commit", boom)
        assert main(["upgrade", "head", "data/a.fits"]) == 1
    manifest = project / "rectifits-manifest.json"
    assert not manifest.exists() or "a.fits" not in manifest.read_text()
    assert main(["current"]) == 0  # no stamp mismatch


def _md5(p):
    import hashlib
    return hashlib.md5(p.read_bytes()).hexdigest()


def test_copy_to_upgrades_a_copy_and_leaves_the_original(project):
    write_rev(project, "aaaa_fix_dates.py", REV1)
    a = project / "data" / "a.fits"
    before = _md5(a)
    assert main(["upgrade", "head", "data/a.fits", "--copy-to", "out"]) == 0
    copy = project / "out" / "a.fits"
    assert _md5(a) == before                      # original untouched
    assert hdr(copy)["RECTREV"] == "aaaa00000001" and hdr(copy)["DATE-OBS"] == "2024-03-05T12:30:00"
    manifest = json.loads((project / "rectifits-manifest.json").read_text())
    assert manifest == {"out/a.fits": "aaaa00000001"}  # the copy's entry; none for the original
    # the copy carries on from its own stamp: downgrade it in place
    assert main(["downgrade", "base", "out/a.fits"]) == 0
    assert "RECTREV" not in hdr(copy) and "DATEOBS" in hdr(copy)


def test_copy_to_starts_from_the_originals_revision(project):
    write_rev(project, "aaaa_fix_dates.py", REV1)
    write_rev(project, "bbbb_exptime.yaml", REV2_YAML)
    assert main(["upgrade", "aaaa00000001", "data/a.fits"]) == 0
    assert main(["upgrade", "head", "data/a.fits", "--copy-to", "out"]) == 0
    assert hdr(project / "out" / "a.fits")["RECTREV"] == "bbbb00000002"
    assert hdr(project / "data" / "a.fits")["RECTREV"] == "aaaa00000001"
    manifest = json.loads((project / "rectifits-manifest.json").read_text())
    assert manifest == {"data/a.fits": "aaaa00000001", "out/a.fits": "bbbb00000002"}


def test_copy_to_follows_symlinks_and_refuses_to_overwrite(project, capsys):
    """A git-annex file is a read-only symlink; the copy is a plain, writable file."""
    write_rev(project, "aaaa_fix_dates.py", REV1)
    obj = project / "objects" / "MD5E-a.fits"
    obj.parent.mkdir()
    (project / "data" / "a.fits").rename(obj)
    obj.chmod(0o444)
    (project / "data" / "a.fits").symlink_to(obj)
    before = _md5(obj)
    assert main(["upgrade", "head", "data/a.fits", "--copy-to", "out"]) == 0
    copy = project / "out" / "a.fits"
    assert not copy.is_symlink() and hdr(copy)["RECTREV"] == "aaaa00000001"
    assert _md5(obj) == before
    # a second run doesn't overwrite the existing copy
    assert main(["upgrade", "head", "data/a.fits", "--copy-to", "out"]) == 1
    assert "already exists" in capsys.readouterr().out


def test_copy_to_removes_the_copy_when_migration_fails(project):
    write_rev(project, "r1.py", 'revision = "r1"\ndown_revision = None\n'
              'def upgrade(op):\n    raise RuntimeError("bad revision")\n'
              'def downgrade(op):\n    pass\n')
    assert main(["upgrade", "head", "data/a.fits", "--copy-to", "out"]) == 1
    assert not (project / "out" / "a.fits").exists()


def test_copy_to_dry_run_copies_nothing(project):
    write_rev(project, "aaaa_fix_dates.py", REV1)
    assert main(["upgrade", "head", "data/a.fits", "--copy-to", "out", "--dry-run"]) == 0
    assert not (project / "out").exists()
    assert main(["upgrade", "head", "data/a.fits", "--copy-to", "out", "--backup"]) == 2


def test_empty_versions_dir_says_so(project, capsys):
    assert main(["upgrade", "head", "data/a.fits"]) == 1
    out = capsys.readouterr().out
    assert "No revisions found in" in out and "package =" in out


@pytest.mark.parametrize("mode", ["sidecar", "both"])
def test_interrupted_run_can_be_repeated(project, monkeypatch, mode):
    """Files finished before an interruption are recorded, so no revision runs twice."""
    from rectifits import runner

    toml = project / "rectifits.toml"
    toml.write_text(toml.read_text().replace('stamp = "both"', f'stamp = "{mode}"'))
    write_rev(project, "r1.py", 'revision = "r1"\ndown_revision = None\n'
              'def upgrade(op):\n    op.set("COUNT", op.get("COUNT", 0) + 1)\n')
    real, calls = runner._migrate_one, []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(runner, "_migrate_one", interrupted)
        with pytest.raises(KeyboardInterrupt):
            main(["upgrade"])
    assert main(["upgrade"]) == 0
    assert [hdr(project / "data" / f)["COUNT"] for f in ("a.fits", "b.fits")] == [1, 1]


def test_backups_are_never_overwritten(project):
    write_rev(project, "aaaa_fix_dates.py", REV1)
    write_rev(project, "bbbb_exptime.yaml", REV2_YAML)
    a = project / "data" / "a.fits"
    versions = [a.read_bytes()]
    assert main(["upgrade", "aaaa00000001", "data/a.fits", "--backup"]) == 0
    versions.append(a.read_bytes())
    assert main(["upgrade", "head", "data/a.fits", "--backup"]) == 0
    versions.append(a.read_bytes())
    assert main(["downgrade", "-1", "data/a.fits", "--backup"]) == 0
    names = ["a.fits.bak", "a.fits.1.bak", "a.fits.2.bak"]
    assert [(a.parent / n).read_bytes() for n in names] == versions


@pytest.mark.parametrize("step", ["rename: {from: OLD, to: NEW, overwrite: true}",
                                  "move: {key: K, from: 0, to: 1, overwrite: true}"])
def test_overwriting_yaml_steps_are_irreversible(project, step):
    """The replaced value is lost, so no downgrade may be generated."""
    write_rev(project, "x.yaml", f"revision: x\nupgrade:\n  - {step}\n")
    assert RevisionGraph.from_directory(project / "migrations" / "versions").revs["x"].downgrade is None
