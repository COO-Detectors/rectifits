"""Python API: fix the headers of FITS or HDF5 data you already have open, in memory.

    import rectifits
    rf = rectifits.load("dtu")                 # an installed revision package
    with fits.open(path) as hdul:
        rf.upgrade(hdul)                       # headers fixed in place; file untouched

    with rf.open(path) as hdul:                # open read-only and fix in one step
        ...

Nothing here writes to disk. CHECKSUM/DATASUM are left as they were, so they
no longer match the edited headers; ``hdul.writeto(..., checksum=True)``
recomputes them if you save a copy.

HDF5: h5py cannot edit a file opened read-only, so the fixes go into an in-memory
copy of the file (memory use is the file's size)::

    f = rf.open("run.h5")                      # in-memory h5py.File, attributes fixed
    with h5py.File(path) as f0:
        f = rf.upgrade(f0).file                # same, from a file you already opened

Revision packages
-----------------
A revision package is an ordinary Python package registered under the
``rectifits.revisions`` entry-point group::

    [project.entry-points."rectifits.revisions"]
    dtu = "dtu_rectifits"

The package may define:

- ``VERSIONS``: directory of revision scripts (default: ``<package>/versions``)
- ``STAMP_KEY``: stamp keyword (default ``RECTREV``)
- ``detect_start(adapter) -> str | None``: the revision an *unstamped* file is
  at, e.g. by recognising which writer version produced it
- ``load_context(path: Path | None) -> Any``: data revisions can read as
  ``op.context``, e.g. the run's ``metadata.yml`` next to the file
- ``LEGACY_KEYS``: keys downstream code reads. Revisions never remove or change
  their original cards, only deprecate them (see :mod:`rectifits.ops`)
"""

from __future__ import annotations

import importlib
import importlib.metadata
import types
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from astropy.io import fits

from rectifits import core
from rectifits.adapters.fits import FitsAdapter
from rectifits.config import CONFIG_NAME, load_config
from rectifits.revision import RevisionGraph

ENTRY_POINT_GROUP = "rectifits.revisions"

_UNSET: Any = object()


class UnsafeModeError(RuntimeError):
    pass


@dataclass
class Result(core.ApplyResult):
    hdul: fits.HDUList | None = None  # FITS: the HDUList that was edited
    file: Any = None  # the edited object: the HDUList, or for HDF5 the h5py.File


def is_hdf5(obj: Any) -> bool:
    return type(obj).__module__.split(".")[0] == "h5py"


_IN_MEMORY: weakref.WeakSet = weakref.WeakSet()  # h5py.Files rectifits made in memory


def memory_file(data: bytes):
    """A writable h5py.File held in memory, from a file's bytes (never saved)."""
    import io

    import h5py

    f = h5py.File(io.BytesIO(data), "r+")
    _IN_MEMORY.add(f)
    return f


def memory_copy(f):
    """An in-memory, writable h5py.File with the same contents as ``f`` (never saved)."""
    if f.mode == "r+":
        f.flush()
    return memory_file(f.id.get_file_image())


def _adapter(obj, stamp_key):
    if is_hdf5(obj):
        from rectifits.adapters.hdf5 import Hdf5Adapter

        return Hdf5Adapter.from_file(obj, stamp_key)
    return FitsAdapter.from_hdulist(obj, stamp_key)


class Rectifier:
    """A set of revisions, ready to apply to open HDULists or (via the CLI) files."""

    def __init__(
        self,
        graph: RevisionGraph,
        stamp_key: str | None = None,
        detect_start: Callable[[Any], str | None] | None = None,
        load_context: Callable[[Path | None], Any] | None = None,
        name: str | None = None,
        versions: Path | None = None,
        legacy_keys: list[str] | None = None,
    ):
        self.graph = graph
        self.versions = versions
        #: Keys downstream code reads; revisions only deprecate them (see rectifits.ops).
        self.legacy_keys = list(legacy_keys or [])
        self.stamp_key = stamp_key
        self.detect_start = detect_start
        self.load_context = load_context
        self.name = name
        #: The Result of the last :meth:`open` of an HDF5 file.
        self.last_result: Result | None = None

    def __repr__(self) -> str:
        return f"<Rectifier {self.name or ''} {len(self.graph.revs)} revisions, heads={self.graph.heads}>"

    @property
    def head(self) -> str | None:
        return self.graph.resolve("head")

    # -- in-memory ---------------------------------------------------------
    def current(self, hdul: fits.HDUList) -> str | None:
        """The revision ``hdul`` is at: its stamp, else ``detect_start``, else base."""
        return self._start(_adapter(hdul, self.stamp_key))

    def upgrade(
        self,
        hdul: fits.HDUList,
        target: str = "head",
        *,
        start: str | None = _UNSET,
        copy: bool = False,
        context: Any = _UNSET,
        allow_update: bool = False,
    ) -> Result:
        """Bring ``hdul``'s headers up to ``target``, in place (or on a copy).

        start: override the revision ``hdul`` is assumed to be at (``None`` = base).
        copy: edit copies of the headers instead; the returned ``Result.hdul`` holds
              them and shares the original data.
        context: passed to revisions as ``op.context``; defaults to the package's
                 ``load_context(filename)``.
        allow_update: permit an HDUList opened with mode='update' or 'append'.
                      astropy writes such lists back to disk on close.

        HDF5: pass an h5py.File. One opened read-only is never edited: the fixes go
        into an in-memory copy, returned as ``Result.file`` (as with ``copy=True``).
        One opened 'r+' is edited on disk only with ``allow_update=True``.
        """
        return self._run(hdul, target, "up", start, copy, context, allow_update)

    def downgrade(self, hdul: fits.HDUList, target: str, **kwargs) -> Result:
        """Take ``hdul``'s headers back to ``target`` (a revision, ``base`` or ``-N``)."""
        return self._run(hdul, target, "down", kwargs.pop("start", _UNSET), kwargs.pop("copy", False),
                         kwargs.pop("context", _UNSET), kwargs.pop("allow_update", False), **kwargs)

    def open(self, path, target: str = "head", *, context: Any = _UNSET, **fits_kwargs) -> fits.HDUList:
        """``fits.open(path)`` read-only, with headers brought to ``target``.

        For an HDF5 file: an in-memory h5py.File holding the file's contents with its
        attributes brought to ``target`` (``fits_kwargs`` are ignored); the original is
        never written. Its ``Result`` is ``rf.last_result``.

        The returned HDUList has a ``rectifits`` attribute holding the ``Result``.
        """
        if _hdf5_path(path):
            f = memory_file(Path(path).read_bytes())
            try:
                self.last_result = self.upgrade(f, target, context=context)
            except BaseException:
                f.close()
                raise
            return f
        if fits_kwargs.get("mode", "readonly") != "readonly":
            raise UnsafeModeError("Rectifier.open only opens files read-only")
        fits_kwargs["mode"] = "readonly"
        hdul = fits.open(path, **fits_kwargs)
        try:
            hdul.rectifits = self.upgrade(hdul, target, context=context)
        except BaseException:
            hdul.close()
            raise
        return hdul

    # -- internals ---------------------------------------------------------
    def _start(self, adapter) -> str | None:
        stamped = adapter.read_stamp()
        if stamped is not None:
            return stamped
        if self.detect_start is not None:
            return self.detect_start(adapter)
        return None

    def _context(self, path: Path | None, context: Any) -> Any:
        if context is not _UNSET:
            return context
        return self.load_context(path) if self.load_context else None

    def _run(self, hdul, target, direction, start, copy, context, allow_update, **extra) -> Result:
        if extra:
            raise TypeError(f"unexpected arguments: {sorted(extra)}")
        if is_hdf5(hdul):
            return self._run_hdf5(hdul, target, direction, start, copy, context, allow_update)
        mode = _file_mode(hdul)
        if mode in ("update", "append") and not allow_update and not copy:
            raise UnsafeModeError(
                f"HDUList is open with mode={mode!r}: astropy would write these in-memory fixes "
                "back to the file on close. Open it read-only, pass copy=True, or allow_update=True."
            )
        work = shallow_copy(hdul) if copy else hdul
        adapter = FitsAdapter.from_hdulist(work, self.stamp_key)
        current = self._start(adapter) if start is _UNSET else start
        r = core.apply(adapter, self.graph, current, target, direction,
                       context=self._context(adapter.path, context), legacy=self.legacy_keys)
        return Result(r.start, r.end, r.applied, r.changes, hdul=work, file=work)

    def _run_hdf5(self, f, target, direction, start, copy, context, allow_update) -> Result:
        if f.mode == "r+" and f not in _IN_MEMORY and not allow_update and not copy:
            raise UnsafeModeError(
                "h5py.File is open for writing: these fixes would go to the file on disk. "
                "Open it read-only (fixes go to an in-memory copy), pass copy=True, or allow_update=True."
            )
        work = memory_copy(f) if (copy or f.mode == "r") else f
        adapter = _adapter(work, self.stamp_key)
        # The copy lives in memory; name the original for load_context.
        path = Path(f.filename) if isinstance(f.filename, str) and Path(f.filename).exists() else None
        try:
            current = self._start(adapter) if start is _UNSET else start
            r = core.apply(adapter, self.graph, current, target, direction,
                           context=self._context(path, context), legacy=self.legacy_keys)
            adapter.commit()
        except BaseException:
            if work is not f:
                work.close()
            raise
        return Result(r.start, r.end, r.applied, r.changes, file=work)


def shallow_copy(hdul: fits.HDUList) -> fits.HDUList:
    """A new HDUList whose headers are independent copies and whose data is shared.

    Compressed image HDUs are decompressed into memory once (astropy cannot share
    their compressed bytes between HDU objects).
    """
    out = []
    for hdu in hdul:
        header = hdu.header.copy()
        if isinstance(hdu, fits.CompImageHDU):
            new = fits.CompImageHDU(data=hdu.data, header=header)
        elif isinstance(hdu, fits.PrimaryHDU):
            new = fits.PrimaryHDU(data=hdu.data, header=header)
        else:
            new = type(hdu)(data=hdu.data, header=header)
        out.append(new)
    return fits.HDUList(out)


def _hdf5_path(path) -> bool:
    return any(str(path).lower().endswith(s) for s in (".h5", ".hdf5", ".hdf", ".he5", ".nxs"))


def _file_mode(hdul: fits.HDUList) -> str | None:
    f = getattr(hdul, "_file", None)
    return getattr(f, "mode", None) if f is not None else None


# -- loading -----------------------------------------------------------------
def load(source: str | Path | types.ModuleType) -> Rectifier:
    """Load revisions from:

    - the name of an installed revision package (``rectifits.revisions`` entry point)
    - an importable module or package name, or a module object
    - a ``rectifits.toml`` file, or a directory containing one
    - a directory of revision scripts
    """
    if isinstance(source, types.ModuleType):
        return _from_module(source)
    if isinstance(source, str) and (ep := _entry_point(source)):
        return _from_module(ep.load(), name=source)
    p = Path(source).expanduser()
    if p.is_file() and p.name == CONFIG_NAME:
        return from_config(p)
    if p.is_dir() and (p / CONFIG_NAME).is_file():
        return from_config(p / CONFIG_NAME)
    if p.is_dir():
        return Rectifier(RevisionGraph.from_directory(p), name=str(p), versions=p)
    return load_package(str(source))


def _entry_point(name: str):
    for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        if ep.name == name:
            return ep
    return None


def load_package(name: str) -> Rectifier:
    """Load an installed revision package (by entry point), or a module, by name. Unlike
    :func:`load`, never takes ``name`` for a file or folder in the current directory."""
    if ep := _entry_point(name):
        return _from_module(ep.load(), name=name)
    if all(part.isidentifier() for part in name.split(".")):
        try:
            return _from_module(importlib.import_module(name))
        except ModuleNotFoundError as e:
            # A package that exists but needs something that doesn't: say what is missing.
            if not (e.name and (name == e.name or name.startswith(e.name + "."))):
                raise
    available = sorted(ep.name for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP))
    raise LookupError(f"Cannot load revisions from {name!r}. Installed revision packages: {available or 'none'}")


def from_config(path: Path) -> Rectifier:
    cfg = load_config(path)
    if cfg.package:
        r = load_package(cfg.package)
        if cfg.stamp_key:
            r.stamp_key = cfg.stamp_key
        return r
    return Rectifier(RevisionGraph.from_directory(cfg.versions), stamp_key=cfg.stamp_key,
                     name=str(path), versions=cfg.versions)


def _from_module(mod: types.ModuleType, name: str | None = None) -> Rectifier:
    versions = getattr(mod, "VERSIONS", None)
    if versions is None:
        file = getattr(mod, "__file__", None)
        if not file:
            raise LookupError(f"{mod.__name__} has no VERSIONS and no __file__ to find versions/ next to")
        versions = Path(file).parent / "versions"
    return Rectifier(
        RevisionGraph.from_directory(Path(versions)),
        stamp_key=getattr(mod, "STAMP_KEY", None),
        detect_start=getattr(mod, "detect_start", None),
        load_context=getattr(mod, "load_context", None),
        name=name or mod.__name__,
        versions=Path(versions),
        legacy_keys=getattr(mod, "LEGACY_KEYS", None),
    )
