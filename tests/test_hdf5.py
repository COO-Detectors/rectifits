"""HDF5 backend: attribute fidelity, comments, safe writes, library mode, CLI."""

import os

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

import rectifits  # noqa: E402
from rectifits.adapters import adapter_for  # noqa: E402
from rectifits.adapters.hdf5 import COMMENTARY_ATTR, COMMENTS_ATTR, Hdf5Adapter  # noqa: E402
from rectifits.cli import main  # noqa: E402
from rectifits.library import UnsafeModeError  # noqa: E402
from rectifits.ops import Operations  # noqa: E402

REV1 = '''
revision = "h1"
down_revision = None
def upgrade(op):
    op.set("FIX Camera/gain", float(op.get("Camera/gain")))
    op.deprecate("Camera/gain", "FIX Camera/gain")
    op.rename("expo", "exposure_s", unit="/frames")
    op.set("telescope", op.get("telescope").strip())
def downgrade(op):
    op.set("telescope", "  T1  ")
    op.rename("exposure_s", "expo", unit="/frames")
    op.undeprecate("Camera/gain")
    op.delete("FIX Camera/gain")
'''
REV2 = '''
revision = "h2"
down_revision = "h1"
def upgrade(op):
    op.drop_deprecated()
    op.set("count", 7)
def downgrade(op):
    op.set("count", 5)
    op.restore_dropped()
'''


def make_h5(path):
    with h5py.File(path, "w") as f:
        f.attrs["Camera/gain"] = "1.5"  # MAGIS-style name with a slash; number stored as text
        f.attrs["telescope"] = np.bytes_(b"  T1  ")  # fixed-length string
        f.attrs["count"] = np.int16(5)
        f.attrs["flag"] = np.bool_(True)
        f.attrs["shape"] = np.array([2, 3], dtype=np.int32)
        f.attrs["names"] = np.array([b"a", b"b"])
        g = f.create_group("frames")
        g.attrs["expo"] = np.float32(0.5)
        g.create_dataset("data", data=np.arange(6).reshape(2, 3))
    return path


def snapshot(path):
    """Every attribute with its stored type, for exact comparisons."""
    out = {}
    with h5py.File(path) as f:
        objs = ["/"]
        f.visit(lambda n: objs.append("/" + n))
        for o in objs:
            for k, v in f[o].attrs.items():
                dt = getattr(v, "dtype", type(v))
                out[(o, k)] = (repr(v.tolist() if isinstance(v, np.ndarray) else v), str(dt))
    return out


@pytest.fixture
def versions(tmp_path):
    v = tmp_path / "versions"
    v.mkdir()
    (v / "h1.py").write_text(REV1)
    (v / "h2.py").write_text(REV2)
    return v


def test_values_are_plain_python(tmp_path):
    p = make_h5(tmp_path / "x.h5")
    with adapter_for(p, writable=False) as a:
        assert a.get("telescope", "/") == "  T1  "
        assert a.get("count", 0) == 5 and type(a.get("count", 0)) is int
        assert a.get("flag", "/") is True
        assert a.get("names", "/") == ["a", "b"]
        assert isinstance(a.get("shape", "/"), np.ndarray)
        assert a.get("expo", "/frames") == 0.5
        assert list(a.keys("/")) == sorted(["Camera/gain", "telescope", "count", "flag", "shape", "names"])
        assert a.get_comment("count", "/") == ""
        assert a.get_comment("missing", "/") is None


def test_upgrade_downgrade_roundtrip_is_exact(tmp_path, versions):
    p = make_h5(tmp_path / "x.h5")
    before = snapshot(p)
    rf = rectifits.load(versions)
    from rectifits import core

    with adapter_for(p, writable=True) as a:
        core.apply(a, rf.graph, None, "h1", "up")
        a.commit()
    with h5py.File(p) as f:
        assert f.attrs["Camera/gain"] == "1.5" and f.attrs["FIX Camera/gain"] == 1.5
        assert f.attrs["telescope"] == b"T1"  # still fixed-length bytes
        assert f.attrs["telescope"].dtype.kind == "S"
        assert "expo" not in f["frames"].attrs and f["frames"].attrs["exposure_s"].dtype == np.float32
        assert f.attrs["rectifits_revision"] == "h1"
        import json

        comments = json.loads(f.attrs[COMMENTS_ATTR])
        assert comments == {"Camera/gain": "DEPRECATED[h1]: use FIX Camera/gain"}
    with adapter_for(p, writable=False) as a:
        op = Operations(a)
        assert [d.key for d in op.deprecated("/")] == ["Camera/gain"]

    with adapter_for(p, writable=True) as a:
        core.apply(a, rf.graph, "h1", "h2", "up")
        a.commit()
    with h5py.File(p) as f:
        assert "Camera/gain" not in f.attrs and COMMENTS_ATTR not in f.attrs
        assert f.attrs["count"] == 7 and f.attrs["count"].dtype == np.int16
        assert COMMENTARY_ATTR in f.attrs  # the dropped attribute is archived

    with adapter_for(p, writable=True) as a:
        core.apply(a, rf.graph, "h2", None, "down")
        a.commit()
    assert snapshot(p) == before  # values, storage types, no rectifits_* left


def test_commit_replaces_file_atomically(tmp_path):
    p = make_h5(tmp_path / "x.h5")
    os.chmod(p, 0o640)
    ino = p.stat().st_ino
    with adapter_for(p, writable=True) as a:
        a.set("count", 9, "/")
        a.commit()
        assert a.get("count", "/") == 9  # still usable after commit
    assert p.stat().st_ino != ino and oct(p.stat().st_mode & 0o777) == "0o640"
    assert not list(tmp_path.glob(".*rectifits-tmp"))

    # A failing write leaves the original alone and no temp file behind.
    before = p.read_bytes()
    with adapter_for(p, writable=True) as a:
        a.set("count", None, "/")
        with pytest.raises(ValueError):
            a.commit()
    assert p.read_bytes() == before and not list(tmp_path.glob(".*rectifits-tmp"))

    # No changes: the file isn't rewritten.
    ino = p.stat().st_ino
    with adapter_for(p, writable=True) as a:
        a.get("count", "/")
        a.commit()
    assert p.stat().st_ino == ino


def test_symlink_refused(tmp_path):
    p = make_h5(tmp_path / "x.h5")
    link = tmp_path / "link.h5"
    link.symlink_to(p)
    with adapter_for(link, writable=True) as a:
        a.set("count", 9, "/")
        with pytest.raises(PermissionError):
            a.commit()


def test_reserved_names(tmp_path):
    p = make_h5(tmp_path / "x.h5")
    with adapter_for(p, writable=False) as a:
        with pytest.raises(KeyError):
            a.set(COMMENTS_ATTR, "{}", "/")


def test_library_open_is_in_memory(tmp_path, versions):
    p = make_h5(tmp_path / "x.h5")
    os.chmod(p, 0o444)  # like a locked annex file
    before = p.read_bytes()
    rf = rectifits.load(versions)
    with rf.open(p) as f:
        assert f.attrs["FIX Camera/gain"] == 1.5 and f.attrs["count"] == 7
        assert rf.last_result.applied == ["h1", "h2"]
        assert f["frames/data"][1, 2] == 5
    assert p.read_bytes() == before


def test_library_upgrade_open_file(tmp_path, versions):
    p = make_h5(tmp_path / "x.h5")
    rf = rectifits.load(versions)
    with h5py.File(p, "r") as f0:
        assert rf.current(f0) is None
        res = rf.upgrade(f0, "h1")
        assert res.file is not f0 and res.file.attrs["telescope"] == b"T1"
        assert f0.attrs["telescope"] == b"  T1  "
        assert rf.current(res.file) == "h1"
        down = rf.downgrade(res.file, "base")  # our in-memory copy: no allow_update needed
        assert down.file is res.file and res.file.attrs["telescope"] == b"  T1  "
        res.file.close()
    with h5py.File(p, "r+") as f0:
        with pytest.raises(UnsafeModeError):
            rf.upgrade(f0)
        res = rf.upgrade(f0, copy=True)
        assert "FIX Camera/gain" not in f0.attrs and res.file.attrs["count"] == 7
        res.file.close()


def test_cli_upgrade_downgrade(tmp_path, versions, capsys):
    p = make_h5(tmp_path / "x.h5")
    before = snapshot(p)
    (tmp_path / "rectifits.toml").write_text(
        f'[rectifits]\nversions = "{versions}"\nstamp = "file"\nfiles = ["*.h5"]\n'
    )
    os.chdir(tmp_path)
    assert main(["upgrade", "head", "x.h5"]) == 0
    with h5py.File(p) as f:
        assert f.attrs["rectifits_revision"] == "h2"
    assert main(["upgrade", "head", "--copy-to", "out", "x.h5"]) == 0  # already at head
    assert main(["downgrade", "base", "x.h5"]) == 0
    assert snapshot(p) == before


def test_adapter_from_file_edits_given_object(tmp_path):
    import io

    p = make_h5(tmp_path / "x.h5")
    f = h5py.File(io.BytesIO(p.read_bytes()), "r+")
    a = Hdf5Adapter.from_file(f)
    a.set("count", 11, "/", comment="a note")
    assert f.attrs["count"] == 5  # nothing until commit
    a.commit()
    assert f.attrs["count"] == 11 and f.attrs["count"].dtype == np.int16
    assert a.get_comment("count", "/") == "a note"
    f.close()


def stored(path):
    """Each root attribute's exact HDF5 type, shape and raw bytes."""
    out = {}
    with h5py.File(path) as f:
        for k in f.attrs:
            aid = f.attrs.get_id(k)
            data = None
            if aid.shape is not None:
                arr = np.empty(aid.shape, dtype=aid.dtype)
                aid.read(arr)
                data = arr.tolist() if arr.dtype.kind == "O" else arr.tobytes()
            out[k] = (aid.get_type().encode(), aid.shape, data)
    return out


def edit(path, fn, revision="r1"):
    with adapter_for(path, writable=True) as a:
        op = Operations(a, revision=revision)
        fn(op)
        a.commit()


@pytest.fixture
def odd(tmp_path):
    """Attributes whose storage is easy to lose."""
    p = tmp_path / "odd.h5"
    with h5py.File(p, "w") as f:
        f.attrs["latin"] = np.bytes_(b"\xb0C")  # not UTF-8
        f.attrs["fixed"] = np.array([b"a", b"bc"])
        f.attrs["grid"] = np.array([[b"a", b"b"], [b"c", b"d"]])
        f.attrs["vlen"] = ["x", "y"]
        f.attrs["text"] = "h\u00e9"
        f.attrs["ascii"] = np.array("t", dtype=h5py.string_dtype("ascii"))
        f.attrs["i16"] = np.int16(3)
        f.attrs["big"] = np.array(3, dtype=">i2")
        f.attrs["flag"] = np.bool_(True)
        f.attrs["nan"] = np.float32("nan")
        f.attrs["floats"] = np.array([1, np.nan], dtype="f4")
    return p


def test_rename_keeps_exact_storage(odd):
    before = stored(odd)
    with h5py.File(odd, "r+") as f:
        f.attrs["none"] = h5py.Empty("f4")
    edit(odd, lambda op: [op.rename(k, "new " + k) for k in op.keys()])
    renamed = stored(odd)
    assert renamed.pop("new none")[1] is None
    assert renamed == {"new " + k: v for k, v in before.items()}
    edit(odd, lambda op: [op.rename(k, k[4:]) for k in op.keys()])
    after = stored(odd)
    assert after.pop("none")[1] is None and after == before


def test_drop_and_restore_keeps_exact_storage(odd):
    before = stored(odd)

    def drop(op):
        for k in op.keys():
            op.deprecate(k)
        op.drop_deprecated()

    def restore(op):
        op.restore_dropped()
        for k in op.keys():
            op.undeprecate(k)

    edit(odd, drop)
    assert set(stored(odd)) == {COMMENTARY_ATTR}
    edit(odd, restore)
    assert stored(odd) == before


def test_restores_archives_without_a_stored_type(odd):
    """Archives written before the type was recorded hold only key, value and comment."""
    edit(odd, lambda op: op.add_commentary('RFDROP r1 0 1/1 |["old", 7, "DEPRECATED[r0]"]|', "HISTORY"))
    edit(odd, lambda op: op.restore_dropped())
    with h5py.File(odd) as f:
        assert f.attrs["old"] == 7


def test_value_too_large_for_the_old_type_is_widened(odd):
    edit(odd, lambda op: op.set("i16", 100000))
    with h5py.File(odd) as f:
        assert f.attrs["i16"] == 100000


def test_editing_text_that_is_not_utf8_keeps_its_bytes(odd):
    edit(odd, lambda op: (op.set("latin", op.get("latin") + "!"), op.set("text", op.get("latin"))))
    with h5py.File(odd) as f:
        assert f.attrs["latin"] == b"\xb0C!" and f.attrs["text"] == b"\xb0C!"


def test_rename_then_edit_keeps_the_type(odd):
    edit(odd, lambda op: (op.rename("i16", "n"), op.set("n", 4)))
    with h5py.File(odd) as f:
        assert f.attrs["n"] == 4 and f.attrs["n"].dtype == np.int16


def test_failed_revision_reverts_dropped_attribute(odd):
    before = stored(odd)

    def fn(op):
        op.rename("fixed", "f2")
        op.deprecate("latin")
        op.drop_deprecated()
        op.revert(op.changes)

    edit(odd, fn)
    assert stored(odd) == before
