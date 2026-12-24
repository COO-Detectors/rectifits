"""HDF5 backend, built on h5py (optional dependency: ``pip install rectifits[hdf5]``).

Units are object paths: ``"/"`` (the root group), ``"/entry/data"``, and so on.
Keys are attribute names on that object.

This backend is a minimal first version; FITS is the primary target.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from rectifits.adapters.base import HeaderAdapter, Unit

DEFAULT_STAMP_KEY = "rectifits_revision"


class Hdf5Adapter(HeaderAdapter):
    default_unit: Unit = "/"

    def __init__(self, path: Path, writable: bool, stamp_key: str | None = None):
        super().__init__(path, writable)
        try:
            import h5py
        except ImportError as e:  # pragma: no cover
            raise ImportError("HDF5 support needs h5py: pip install 'rectifits[hdf5]'") from e
        self.stamp_key = stamp_key or DEFAULT_STAMP_KEY
        # h5py has no in-memory edit mode, so dry runs collect changes in a
        # pending overlay instead of touching the file.
        self._f = h5py.File(self.path, "r+" if writable else "r")
        self._pending: dict[tuple[str, str], Any] = {}

    _DELETED = object()

    def _obj(self, unit: Unit):
        if isinstance(unit, int):
            if unit != 0:
                raise KeyError("HDF5 units are object paths, e.g. '/' or '/entry'")
            unit = "/"
        return self._f[unit]

    def _path(self, unit: Unit) -> str:
        return self._obj(unit).name

    def units(self) -> list[Unit]:
        out = ["/"]
        self._f.visit(lambda name: out.append("/" + name))
        return out

    def has(self, key: str, unit: Unit) -> bool:
        pk = (self._path(unit), key)
        if pk in self._pending:
            return self._pending[pk] is not self._DELETED
        return key in self._obj(unit).attrs

    def get(self, key: str, unit: Unit, default: Any = None) -> Any:
        pk = (self._path(unit), key)
        if pk in self._pending:
            v = self._pending[pk]
            return default if v is self._DELETED else v
        v = self._obj(unit).attrs.get(key, default)
        return v.decode() if isinstance(v, bytes) else v

    def get_comment(self, key: str, unit: Unit) -> str | None:
        return None  # HDF5 attributes have no comment field.

    def set(self, key: str, value: Any, unit: Unit, comment: str | None = None) -> None:
        self._pending[(self._path(unit), key)] = value

    def delete(self, key: str, unit: Unit) -> None:
        if not self.has(key, unit):
            raise KeyError(key)
        self._pending[(self._path(unit), key)] = self._DELETED

    def keys(self, unit: Unit) -> Iterator[str]:
        path = self._path(unit)
        names = set(self._obj(unit).attrs.keys())
        for (p, k), v in self._pending.items():
            if p == path:
                (names.discard if v is self._DELETED else names.add)(k)
        return iter(sorted(names))

    def read_stamp(self) -> str | None:
        v = self.get(self.stamp_key, "/")
        return str(v) if v not in (None, "") else None

    def write_stamp(self, revision: str | None) -> None:
        if revision is None:
            if self.has(self.stamp_key, "/"):
                self.delete(self.stamp_key, "/")
        else:
            self.set(self.stamp_key, revision, "/")

    def commit(self) -> None:
        if not self.writable:
            raise RuntimeError("commit() on a read-only adapter")
        # NOTE: not atomic across attributes yet; HDF5 has no cheap file swap.
        for (path, key), value in self._pending.items():
            attrs = self._f[path].attrs
            if value is self._DELETED:
                del attrs[key]
            else:
                attrs[key] = value
        self._pending.clear()
        self._f.flush()

    def close(self) -> None:
        self._f.close()
