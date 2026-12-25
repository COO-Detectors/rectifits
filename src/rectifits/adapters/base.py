"""Format-neutral interface every file backend implements.

A *unit* is the thing that owns a header: an HDU in FITS (addressed by index
or EXTNAME), a group or dataset in HDF5 (addressed by path).
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any

Unit = int | str

_MISSING = object()


class _Unparsable:
    """Stands in for the value of a card that can't be parsed."""

    def __repr__(self) -> str:
        return "<unparsable>"


UNPARSABLE = _Unparsable()


class HeaderAdapter(ABC):
    """Open a file, read and edit its header keys, and write it back (or not)."""

    #: Unit used when an op does not name one.
    default_unit: Unit = 0
    #: Whether the format can hold NaN and infinity.
    supports_nan: bool = True
    #: Whether keys differing only in case are different keys (which are then unique).
    case_sensitive: bool = True

    def __init__(self, path: Path | None, writable: bool):
        self.path = Path(path) if path is not None else None
        self.writable = writable

    # -- keys -------------------------------------------------------------
    @abstractmethod
    def units(self) -> list[Unit]:
        """Every addressable header unit in the file."""

    @abstractmethod
    def has(self, key: str, unit: Unit) -> bool: ...

    @abstractmethod
    def get(self, key: str, unit: Unit, default: Any = None) -> Any: ...

    @abstractmethod
    def get_comment(self, key: str, unit: Unit) -> str | None: ...

    @abstractmethod
    def set(self, key: str, value: Any, unit: Unit, comment: str | None = None) -> None: ...

    @abstractmethod
    def delete(self, key: str, unit: Unit) -> None: ...

    @abstractmethod
    def keys(self, unit: Unit) -> Iterator[str]: ...

    def get_all(self, key: str, unit: Unit) -> list[Any]:
        """Values of every occurrence of ``key`` (formats with unique keys return 0 or 1)."""
        return [self.get(key, unit)] if self.has(key, unit) else []

    def rename_key(self, old: str, new: str, unit: Unit, nth: int = 0) -> int:
        """Rename occurrence ``nth`` of ``old`` to ``new``, keeping value and comment, and the
        position where the format has one. Returns the renamed key's occurrence index among
        keys called ``new``. This fallback (no duplicates, no positions) suits HDF5."""
        if nth not in (0, -1):
            raise KeyError(f"{type(self).__name__} has no duplicate keys")
        value, comment = self.get(old, unit), self.get_comment(old, unit)
        self.delete(old, unit)
        self.set(new, value, unit, comment)
        return 0

    # -- card-level access (positions, duplicates) ---------------------------
    # Fallbacks for formats without ordered, duplicable cards (HDF5).
    def cards(self, unit: Unit) -> list[tuple[str, Any, str | None]]:
        """``(key, value, comment)`` for every keyword card, in order. The value of a card
        that can't be parsed is ``UNPARSABLE``."""
        return [(k, self.get(k, unit), self.get_comment(k, unit)) for k in self.keys(unit)]

    def set_comment(self, key: str, comment: str, unit: Unit, nth: int = 0) -> None:
        self.set(key, self.get(key, unit), unit, comment)

    def insert_after(self, anchor: str, nth: int, key: str, value: Any, comment: str | None,
                     unit: Unit) -> int | None:
        """Add ``key`` right after occurrence ``nth`` of ``anchor`` (fallback: anywhere).
        Returns its position, for formats that have one."""
        self.set(key, value, unit, comment)
        return None

    def delete_card(self, key: str, unit: Unit, nth: int = 0) -> tuple[int | None, str, Any]:
        """Remove one card; return ``(position, text, card)``. ``card`` is for
        :meth:`insert_card`, to undo it. ``text`` is the card serialised as a string (FITS:
        its card image; otherwise JSON ``[key, value, comment]``), as HISTORY archives hold."""
        text = card_to_json(key, self.get(key, unit), self.get_comment(key, unit))
        self.delete(key, unit)
        return None, text, text

    def delete_at(self, position: int, key: str, unit: Unit) -> None:
        """Remove the card at ``position``, which should be called ``key``."""
        self.delete(key, unit)

    def parse_card(self, text: str) -> tuple[Any, str, str]:
        """``(card, key, comment)`` from a :meth:`delete_card` text; ``card`` goes to :meth:`insert_card`."""
        key, _, comment = card_from_json(text)
        return text, key, comment or ""

    def insert_card(self, position: int | None, card: Any, unit: Unit) -> int | None:
        """Re-insert a card returned by :meth:`delete_card` (or parsed from its text), at the
        end if ``position`` is None. Returns its position, for formats that have one."""
        key, value, comment = card_from_json(card) if isinstance(card, str) else card
        self.set(key, value, unit, comment)
        return None

    def card_index(self, key: str, unit: Unit, nth: int = 0) -> int | None:
        """Position of a card, for formats where order means something (else None)."""
        return None

    # -- commentary cards (FITS COMMENT/HISTORY) ----------------------------
    def commentary(self, kind: str, unit: Unit) -> list[str]:
        """Texts of every ``kind`` card (``COMMENT`` or ``HISTORY``) in ``unit``."""
        return []

    def add_commentary(self, kind: str, text: str, unit: Unit) -> None:
        raise NotImplementedError(f"{type(self).__name__} has no {kind} cards")

    def delete_commentary(self, kind: str, text: str, unit: Unit) -> int | None:
        """Remove the last ``kind`` card whose text equals ``text``; return the position it
        had (for :meth:`insert_commentary`), or None if there is none."""
        raise NotImplementedError(f"{type(self).__name__} has no {kind} cards")

    def insert_commentary(self, kind: str, text: str, position: int, unit: Unit) -> None:
        """Put back a card removed by :meth:`delete_commentary`."""
        raise NotImplementedError(f"{type(self).__name__} has no {kind} cards")

    def restore_header(self, header: Any, unit: Unit) -> None:
        """Put back a whole header copied earlier."""
        raise NotImplementedError(f"{type(self).__name__} can't restore whole headers")

    # -- revision stamp ----------------------------------------------------
    @abstractmethod
    def read_stamp(self) -> str | None: ...

    @abstractmethod
    def write_stamp(self, revision: str | None) -> None:
        """Write the revision stamp; ``None`` removes it."""

    # -- lifecycle ---------------------------------------------------------
    @abstractmethod
    def commit(self) -> None:
        """Flush changes to disk. Only called when ``writable`` is true."""

    def _own_path(self) -> Path:
        """The file to commit to."""
        if self.path is None:
            raise RuntimeError("no file on disk to write to")
        return self.path

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def check_replaceable(path: Path) -> None:
    """Refuse to replace a file that is a symlink or that its owner made read-only.
    (Renaming a new file over it would succeed, whatever its permissions.)"""
    if path.is_symlink():
        raise PermissionError(
            f"{path.name} is a symlink (a locked git-annex file?); refusing to write "
            "through it. Unlock it first (e.g. 'git annex unlock'), or use --copy-to / the library."
        )
    if not os.access(path, os.W_OK):
        raise PermissionError(f"{path.name} is read-only; make it writable first, or use --copy-to")


def adapter_for(path: Path, writable: bool, stamp_key: str | None = None) -> HeaderAdapter:
    """Pick a backend by file extension."""
    path = Path(path)
    suffixes = "".join(path.suffixes).lower()
    if any(suffixes.endswith(s) for s in (".fits", ".fit", ".fts", ".fits.gz", ".fz")):
        from rectifits.adapters.fits import FitsAdapter

        return FitsAdapter(path, writable, stamp_key=stamp_key)
    if any(suffixes.endswith(s) for s in (".h5", ".hdf5", ".hdf", ".he5", ".nxs")):
        from rectifits.adapters.hdf5 import Hdf5Adapter

        return Hdf5Adapter(path, writable, stamp_key=stamp_key)
    raise ValueError(f"No adapter for file type: {path.name}")


def card_to_json(key: str, value: Any, comment: str | None, storage: str | None = None) -> str:
    """``storage`` (optional) describes the format's own stored type of the value."""
    import json

    import numpy as np

    if isinstance(value, np.ndarray):
        value = {"__ndarray__": value.tolist(), "dtype": value.dtype.str}
    elif isinstance(value, np.generic):
        value = value.item()
    return json.dumps([key, value, comment or ""] + ([storage] if storage else []))


def card_from_json(text: str) -> tuple[str, Any, str]:
    import json

    import numpy as np

    key, value, comment = json.loads(text)[:3]
    if isinstance(value, dict) and "__ndarray__" in value:
        value = np.array(value["__ndarray__"], dtype=value["dtype"])
    return key, value, comment
