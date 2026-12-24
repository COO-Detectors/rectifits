"""Python API: fix the headers of FITS data you already have open, in memory.

    import rectifits
    rf = rectifits.load("dtu")                 # an installed revision package
    with fits.open(path) as hdul:
        rf.upgrade(hdul)                       # headers fixed in place; file untouched

    with rf.open(path) as hdul:                # open read-only and fix in one step
        ...

Nothing here writes to disk. CHECKSUM/DATASUM are left as they were, so they
no longer match the edited headers; ``hdul.writeto(..., checksum=True)``
recomputes them if you save a copy.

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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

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
    hdul: fits.HDUList | None = None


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

    def __repr__(self) -> str:
        return f"<Rectifier {self.name or ''} {len(self.graph.revs)} revisions, heads={self.graph.heads}>"

    @property
    def head(self) -> str | None:
        return self.graph.resolve("head")

    # -- in-memory ---------------------------------------------------------
    def current(self, hdul: fits.HDUList) -> str | None:
        """The revision ``hdul`` is at: its stamp, else ``detect_start``, else base."""
        adapter = FitsAdapter.from_hdulist(hdul, self.stamp_key)
        return self._start(adapter)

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
        """
        return self._run(hdul, target, "up", start, copy, context, allow_update)

    def downgrade(self, hdul: fits.HDUList, target: str, **kwargs) -> Result:
        """Take ``hdul``'s headers back to ``target`` (a revision, ``base`` or ``-N``)."""
        return self._run(hdul, target, "down", kwargs.pop("start", _UNSET), kwargs.pop("copy", False),
                         kwargs.pop("context", _UNSET), kwargs.pop("allow_update", False), **kwargs)

    def open(self, path, target: str = "head", *, context: Any = _UNSET, **fits_kwargs) -> fits.HDUList:
        """``fits.open(path)`` read-only, with headers brought to ``target``.

        The returned HDUList has a ``rectifits`` attribute holding the ``Result``.
        """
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
        return Result(r.start, r.end, r.applied, r.changes, hdul=work)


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
    if isinstance(source, str):
        eps = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
        match = [ep for ep in eps if ep.name == source]
        if match:
            return _from_module(match[0].load(), name=source)
    p = Path(source).expanduser()
    if p.is_file() and p.name == CONFIG_NAME:
        return from_config(p)
    if p.is_dir() and (p / CONFIG_NAME).is_file():
        return from_config(p / CONFIG_NAME)
    if p.is_dir():
        return Rectifier(RevisionGraph.from_directory(p), name=str(p), versions=p)
    if isinstance(source, str):
        try:
            return _from_module(importlib.import_module(source))
        except ModuleNotFoundError:
            pass
    available = sorted(ep.name for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP))
    raise LookupError(f"Cannot load revisions from {source!r}. Installed revision packages: {available or 'none'}")


def from_config(path: Path) -> Rectifier:
    cfg = load_config(path)
    if cfg.package:
        r = load(cfg.package)
        if cfg.stamp_key:
            r.stamp_key = cfg.stamp_key
        return r
    return Rectifier(RevisionGraph.from_directory(cfg.versions), stamp_key=cfg.stamp_key,
                     name=str(path), versions=cfg.versions)


def _from_module(mod: types.ModuleType, name: str | None = None) -> Rectifier:
    versions = getattr(mod, "VERSIONS", None)
    if versions is None:
        if not getattr(mod, "__file__", None):
            raise LookupError(f"{mod.__name__} has no VERSIONS and no __file__ to find versions/ next to")
        versions = Path(mod.__file__).parent / "versions"
    return Rectifier(
        RevisionGraph.from_directory(Path(versions)),
        stamp_key=getattr(mod, "STAMP_KEY", None),
        detect_start=getattr(mod, "detect_start", None),
        load_context=getattr(mod, "load_context", None),
        name=name or mod.__name__,
        versions=Path(versions),
        legacy_keys=getattr(mod, "LEGACY_KEYS", None),
    )
