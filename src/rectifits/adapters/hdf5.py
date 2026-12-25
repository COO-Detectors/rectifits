"""HDF5 backend, built on h5py (optional dependency: ``pip install rectifits[hdf5]``).

Units are object paths: ``"/"`` (the root group), ``"/entry/data"``, and so on
(``0`` means ``"/"``). Keys are attribute names on that object; names may contain
``/`` (e.g. ``"Camera/gain"``), since they are never resolved as paths.

Values are returned as plain Python where possible: numpy scalars become ``int``,
``float`` or ``bool``, bytes become ``str``; arrays stay numpy arrays (string arrays
become lists of ``str``). When a revision overwrites an attribute with a value of the
same kind, the attribute keeps its stored type (fixed-length vs variable-length string,
``int16`` vs ``int64``, ...), so a downgrade restores the file faithfully. A value that
doesn't fit the old type (100000 in an ``int16``) is stored in a wider one. An attribute
that is only renamed, or dropped and restored, keeps its exact stored type and bytes.
Bytes that aren't valid UTF-8 come back as surrogate escapes (``b"\\xb0C"`` ->
``"\\udcb0C"``), which are turned back into the same bytes when written.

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

import base64
import json
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rectifits.adapters.base import HeaderAdapter, Unit, card_from_json, card_to_json, check_replaceable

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
        return v.decode("utf-8", errors="surrogateescape")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray) and v.dtype.kind in "OSU":
        return [to_python(x) for x in v.tolist()]
    if isinstance(v, list):  # rows of a multi-dimensional string array
        return [to_python(x) for x in v]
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
        return a.dtype.kind == b.dtype.kind and bool(np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"))
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(
            same_value(x, y) for x, y in zip(a, b, strict=True))
    return _kind(a) == _kind(b) and bool(a == b or (a != a and b != b))  # NaN equals NaN


def _storable(value: Any, old_raw: Any) -> Any:
    """``value`` in the storage type of the attribute it replaces, when the kinds match."""
    if value is None:
        raise ValueError("HDF5 attributes cannot hold None; delete the attribute instead")
    if isinstance(value, str) and any("\udc80" <= c <= "\udcff" for c in value):
        return np.bytes_(_encode(value))  # not text h5py can store as UTF-8
    if old_raw is None or _kind(value) != _kind(old_raw):
        return value
    if isinstance(value, str):
        if isinstance(old_raw, (bytes, np.bytes_)):
            return np.bytes_(value.encode("utf-8"))
        return value
    if isinstance(old_raw, np.generic) and not isinstance(value, np.ndarray):
        try:
            cast = np.asarray(value, dtype=old_raw.dtype)[()]
        except OverflowError:  # doesn't fit: let h5py pick a wider type
            return value
        if cast == value:
            return cast
    return value


def _encode(v: Any) -> Any:
    """Strings (also inside nested lists) as bytes: the inverse of :func:`to_python`."""
    if isinstance(v, str):
        return v.encode("utf-8", errors="surrogateescape")
    return [_encode(x) for x in v] if isinstance(v, (list, tuple)) else v


@dataclass
class _Stored:
    """An attribute exactly as stored: its HDF5 type and data, and what they read as."""

    value: Any  # as rectifits sees it
    raw: Any  # as h5py returns it
    tid: Any  # h5py TypeID
    data: np.ndarray | None  # None: an empty (null dataspace) attribute

    @classmethod
    def read(cls, attrs, key: str) -> _Stored:
        raw = attrs[key]
        aid = attrs.get_id(key)
        data = None
        if aid.shape is not None:
            data = np.empty(aid.shape, dtype=aid.dtype)
            aid.read(data)
            if data.dtype.kind == "O":  # strings as bytes, in case they aren't valid UTF-8
                flat = [_encode(x) for x in data.ravel().tolist()]
                data = np.empty(data.size, dtype=data.dtype)
                data[:] = flat
                data = data.reshape(aid.shape)
        return cls(to_python(raw), raw, aid.get_type().copy(), data)

    @classmethod
    def from_type(cls, value: Any, storage: str) -> _Stored:
        """From a value and the :attr:`storage` text archived with it."""
        tid = _h5py().h5t.decode(base64.b64decode(storage))
        data = np.array(_encode(value), dtype=tid.dtype)
        return cls(value, data[()], tid, data)

    @property
    def storage(self) -> str:
        """The HDF5 type as text, for archiving."""
        return base64.b64encode(self.tid.encode()).decode("ascii")

    def write(self, obj, key: str) -> None:
        h5a, h5s = _h5py().h5a, _h5py().h5s
        if self.data is None:
            h5a.create(obj.id, key.encode("utf-8"), self.tid, h5s.create(h5s.NULL))
            return
        space = h5s.create_simple(self.data.shape) if self.data.shape else h5s.create(h5s.SCALAR)
        h5a.create(obj.id, key.encode("utf-8"), self.tid, space).write(self.data)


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
        # How to store a key created by a rename or a restore: as the original attribute was.
        self._stored: dict[tuple[str, str], _Stored] = {}

    @classmethod
    def from_file(cls, f, stamp_key: str | None = None) -> Hdf5Adapter:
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
        out: list[Unit] = ["/"]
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
        self._stored.pop((self._path(unit), key), None)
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
        stored = self._storage(old, unit)
        out = super().rename_key(old, new, unit, nth)
        if stored is not None:
            self._stored[(self._path(unit), new)] = stored
        return out

    def _storage(self, key: str, unit: Unit) -> _Stored | None:
        """How ``key`` is stored (or will be), if it comes from an existing attribute."""
        pk = (self._path(unit), key)
        if pk in self._stored:
            return self._stored[pk]
        attrs = self._attrs(unit)
        if self._pending.get(pk) is self._DELETED or key not in attrs:
            return None
        return _Stored.read(attrs, key)

    def delete_card(self, key: str, unit: Unit, nth: int = 0) -> tuple[int | None, str, Any]:
        value, stored = self.get(key, unit), self._storage(key, unit)
        storage = None
        if stored is not None and stored.data is not None and same_value(stored.value, value):
            storage = stored.storage
        text = card_to_json(key, value, self.get_comment(key, unit), storage)
        self.delete(key, unit)
        return None, text, text

    def insert_card(self, position: int | None, card: Any, unit: Unit) -> None:
        super().insert_card(position, card, unit)
        fields = json.loads(card) if isinstance(card, str) else card
        if len(fields) > 3:  # archived with its stored type
            key, value, _ = card_from_json(card)
            self._stored[(self._path(unit), key)] = _Stored.from_type(value, fields[3])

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

    def delete_commentary(self, kind: str, text: str, unit: Unit) -> int | None:
        d = self._load_json(unit, COMMENTARY_ATTR, self._commentary)
        texts = d.get(kind.upper(), [])
        for i in range(len(texts) - 1, -1, -1):  # the last match, as FITS does
            if texts[i] == text:
                del texts[i]
                self._changed = True
                if not texts:
                    del d[kind.upper()]
                return i
        return None

    def insert_commentary(self, kind: str, text: str, position: int, unit: Unit) -> None:
        self._changed = True
        self._load_json(unit, COMMENTARY_ATTR, self._commentary).setdefault(kind.upper(), []).insert(position, text)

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
                continue
            stored = self._stored.get((path, key))
            if stored is None and old is not None and same_value(to_python(old), value):
                continue
            exact = stored is not None and same_value(stored.value, value)
            new = None if exact else _storable(value, stored.raw if stored is not None else old)
            if old is not None:
                del attrs[key]  # so a changed shape or type can be written
            if stored is not None and exact:
                stored.write(f[path], key)
            else:
                attrs[key] = new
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
        self._stored.clear()
        self._changed = False

    def _commit_by_copy(self) -> None:
        h5py = _h5py()
        path = self._own_path()
        check_replaceable(path)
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
