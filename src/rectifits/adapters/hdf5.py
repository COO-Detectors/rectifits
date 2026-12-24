"""HDF5 backend, built on h5py (optional dependency: ``pip install rectifits[hdf5]``).

Units are object paths: ``"/"`` (the root group), ``"/entry/data"``, and so on
(``0`` means ``"/"``). Keys are attribute names on that object; names may contain
``/`` (e.g. ``"Camera/gain"``), since they are never resolved as paths.

Values are returned as plain Python where possible: numpy scalars become ``int``,
``float`` or ``bool``, bytes become ``str``; arrays stay numpy arrays (string arrays
become lists of ``str``). When a revision overwrites an attribute with a value of the
same kind, the attribute keeps its stored type (fixed-length vs variable-length string,
``int16`` vs ``int64``, ...), so a downgrade restores the file faithfully.

HDF5 attributes have no comment field. Comments (deprecation markers, units notes)
are kept in one JSON attribute per object, ``rectifits_comments``
(``{"key": "comment"}``), and COMMENT/HISTORY texts in ``rectifits_commentary``
(``{"HISTORY": [...]}``). Each is created only when needed and removed when it empties,
so a full downgrade leaves no trace. Neither shows up in :meth:`keys`.

Writing: edits collect in an overlay and touch nothing until :meth:`commit`. A file on
disk is then copied next to itself, the copy edited, flushed and fsynced, and renamed
over the original, so a failed commit leaves the original untouched. An adapter made
with :meth:`from_file` (library mode) edits the given, already-open h5py.File directly.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from rectifits.adapters.base import HeaderAdapter, Unit

DEFAULT_STAMP_KEY = "rectifits_revision"
COMMENTS_ATTR = "rectifits_comments"
COMMENTARY_ATTR = "rectifits_commentary"
_RESERVED = (COMMENTS_ATTR, COMMENTARY_ATTR)


def _h5py():
    try:
        import h5py
    except ImportError as e:  # pragma: no cover
        raise ImportError("HDF5 support needs h5py: pip install 'rectifits[hdf5]'") from e
    return h5py


def to_python(v: Any) -> Any:
    """An attribute value as rectifits sees it."""
    if isinstance(v, (bytes, np.bytes_)):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray) and v.dtype.kind in "OSU":
        return [to_python(x) for x in v.tolist()]
    return v


def _kind(v: Any) -> str:
    if isinstance(v, (bool, np.bool_)):
        return "b"
    if isinstance(v, (int, np.integer)):
        return "i"
    if isinstance(v, (float, np.floating)):
        return "f"
    if isinstance(v, (str, bytes, np.bytes_, np.str_)):
        return "s"
    return type(v).__name__


def same_value(a: Any, b: Any) -> bool:
    """Equal value *and* kind (``True`` != ``1``, ``"1"`` != ``1``)."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype.kind == b.dtype.kind and a.shape == b.shape and bool(np.all(a == b))
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(
            same_value(x, y) for x, y in zip(a, b))
    return _kind(a) == _kind(b) and bool(a == b)


def _storable(value: Any, old_raw: Any) -> Any:
    """``value`` in the storage type of the attribute it replaces, when the kinds match."""
    if value is None:
        raise ValueError("HDF5 attributes cannot hold None; delete the attribute instead")
    if old_raw is None or _kind(value) != _kind(old_raw):
        return value
    if isinstance(value, str):
        if isinstance(old_raw, (bytes, np.bytes_)):
            return np.bytes_(value.encode("utf-8"))
        return value
    if isinstance(old_raw, np.generic) and not isinstance(value, np.ndarray):
        cast = np.asarray(value, dtype=old_raw.dtype)[()]
        if cast == value:
            return cast
    return value


class Hdf5Adapter(HeaderAdapter):
    default_unit: Unit = "/"
    _DELETED = object()

    def __init__(self, path: Path | None, writable: bool, stamp_key: str | None = None, *, _file=None):
        super().__init__(Path(path) if path is not None else None, writable)
        h5py = _h5py()
        self.stamp_key = stamp_key or DEFAULT_STAMP_KEY
        self._owns_file = _file is None
        self._f = h5py.File(self.path, "r") if _file is None else _file
        self._pending: dict[tuple[str, str], Any] = {}
        self._comments: dict[str, dict[str, str]] = {}  # loaded/edited per object
        self._commentary: dict[str, dict[str, list[str]]] = {}
        self._changed = False
        # Storage type to use for a key created by a rename: the original attribute's raw value.
        self._like: dict[tuple[str, str], Any] = {}

    @classmethod
    def from_file(cls, f, stamp_key: str | None = None) -> "Hdf5Adapter":
        """Library mode: edit an open h5py.File (commit writes into it, nowhere else)."""
        path = Path(f.filename) if isinstance(f.filename, str) and f.filename else None
        return cls(path, writable=True, stamp_key=stamp_key, _file=f)

    # -- units ---------------------------------------------------------------
    def _path(self, unit: Unit) -> str:
        if isinstance(unit, int):
            if unit != 0:
                raise KeyError("HDF5 units are object paths, e.g. '/' or '/entry'")
            return "/"
        p = "/" + str(unit).strip("/")
        if p not in self._f:
            raise KeyError(f"no HDF5 object {p!r}")
        return p

    def _attrs(self, unit: Unit):
        return self._f[self._path(unit)].attrs

    def units(self) -> list[Unit]:
        out = ["/"]
        self._f.visit(lambda name: out.append("/" + name))
        return out

    # -- values ----------------------------------------------------------------
    def has(self, key: str, unit: Unit) -> bool:
        pk = (self._path(unit), key)
        if pk in self._pending:
            return self._pending[pk] is not self._DELETED
        return key in self._attrs(unit)

    def get(self, key: str, unit: Unit, default: Any = None) -> Any:
        pk = (self._path(unit), key)
        if pk in self._pending:
            v = self._pending[pk]
            return default if v is self._DELETED else v
        attrs = self._attrs(unit)
        return to_python(attrs[key]) if key in attrs else default

    def set(self, key: str, value: Any, unit: Unit, comment: str | None = None) -> None:
        if key in _RESERVED:
            raise KeyError(f"{key!r} is reserved for rectifits")
        self._pending[(self._path(unit), key)] = value
        self._changed = True
        if comment is not None:
            self._set_comment(key, comment, unit)

    def delete(self, key: str, unit: Unit) -> None:
        if not self.has(key, unit):
            raise KeyError(key)
        self._pending[(self._path(unit), key)] = self._DELETED
        self._changed = True
        self._set_comment(key, "", unit)

    def keys(self, unit: Unit) -> Iterator[str]:
        path = self._path(unit)
        names = [k for k in self._attrs(unit).keys() if k not in _RESERVED]
        seen = set(names)
        for (p, k), v in self._pending.items():
            if p != path:
                continue
            if v is self._DELETED:
                if k in seen:
                    names.remove(k)
                    seen.discard(k)
            elif k not in seen:
                names.append(k)
                seen.add(k)
        return iter(names)

    def rename_key(self, old: str, new: str, unit: Unit, nth: int = 0) -> int:
        path = self._path(unit)
        attrs = self._attrs(unit)
        like = self._like.get((path, old))
        if like is None and (path, old) not in self._pending and old in attrs:
            like = attrs[old]
        out = super().rename_key(old, new, unit, nth)
        if like is not None:
            self._like[(path, new)] = like
        return out

    # -- comments (JSON attribute per object) ---------------------------------
    def _load_json(self, unit: Unit, attr: str, cache: dict) -> dict:
        path = self._path(unit)
        if path not in cache:
            raw = self._f[path].attrs.get(attr)
            cache[path] = json.loads(to_python(raw)) if raw is not None else {}
        return cache[path]

    def get_comment(self, key: str, unit: Unit) -> str | None:
        if not self.has(key, unit):
            return None
        return self._load_json(unit, COMMENTS_ATTR, self._comments).get(key, "")

    def _set_comment(self, key: str, comment: str, unit: Unit) -> None:
        c = self._load_json(unit, COMMENTS_ATTR, self._comments)
        self._changed = True
        if comment:
            c[key] = comment
        else:
            c.pop(key, None)

    def set_comment(self, key: str, comment: str, unit: Unit, nth: int = 0) -> None:
        if not self.has(key, unit):
            raise KeyError(key)
        self._set_comment(key, comment, unit)

    def commentary(self, kind: str, unit: Unit) -> list[str]:
        return list(self._load_json(unit, COMMENTARY_ATTR, self._commentary).get(kind.upper(), []))

    def add_commentary(self, kind: str, text: str, unit: Unit) -> None:
        self._changed = True
        self._load_json(unit, COMMENTARY_ATTR, self._commentary).setdefault(kind.upper(), []).append(text)

    def delete_commentary(self, kind: str, text: str, unit: Unit) -> bool:
        d = self._load_json(unit, COMMENTARY_ATTR, self._commentary)
        texts = d.get(kind.upper(), [])
        for i in range(len(texts) - 1, -1, -1):  # the last match, as FITS does
            if texts[i] == text:
                del texts[i]
                self._changed = True
                if not texts:
                    del d[kind.upper()]
                return True
        return False

    # -- stamp -----------------------------------------------------------------
    def read_stamp(self) -> str | None:
        v = self.get(self.stamp_key, "/")
        return str(v) if v not in (None, "") else None

    def write_stamp(self, revision: str | None) -> None:
        if revision is None:
            if self.has(self.stamp_key, "/"):
                self.delete(self.stamp_key, "/")
        else:
            self.set(self.stamp_key, revision, "/")

    # -- writing ---------------------------------------------------------------
    def _apply_to(self, f) -> None:
        """Write the overlay into the open, writable h5py.File ``f``."""
        for (path, key), value in self._pending.items():
            attrs = f[path].attrs
            old = attrs[key] if key in attrs else None
            if value is self._DELETED:
                if old is not None:
                    del attrs[key]
            elif old is None or not same_value(to_python(old), value):
                like = old if old is not None else self._like.get((path, key))
                if old is not None:
                    del attrs[key]  # so a changed shape or type can be written
                attrs[key] = _storable(value, like)
        for attr, cache in ((COMMENTS_ATTR, self._comments), (COMMENTARY_ATTR, self._commentary)):
            for path, d in cache.items():
                attrs = f[path].attrs
                old = to_python(attrs[attr]) if attr in attrs else None
                if not d:
                    if old is not None:
                        del attrs[attr]
                elif old is None or json.loads(old) != d:
                    attrs[attr] = json.dumps(d, sort_keys=True)

    def commit(self) -> None:
        if not self.writable:
            raise RuntimeError("commit() on a read-only adapter")
        if not self._owns_file:
            self._apply_to(self._f)
            self._f.flush()
        elif self._changed:
            self._commit_by_copy()
        self._pending.clear()
        self._comments.clear()
        self._commentary.clear()
        self._like.clear()
        self._changed = False

    def _commit_by_copy(self) -> None:
        h5py = _h5py()
        path = self.path
        if path.is_symlink():
            raise PermissionError(f"{path} is a symlink (a locked git-annex file?); unlock it first")
        tmp = path.with_name(f".{path.name}.rectifits-tmp")
        self._f.close()
        try:
            shutil.copy2(path, tmp)
            with h5py.File(tmp, "r+") as f:
                self._apply_to(f)
            with open(tmp, "rb+") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        finally:
            self._f = h5py.File(path, "r")

    def close(self) -> None:
        if self._owns_file:
            self._f.close()
