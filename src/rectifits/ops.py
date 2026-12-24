"""The ``op`` object handed to every revision's ``upgrade(op)`` / ``downgrade(op)``.

Every change is recorded in ``op.changes`` with the value it replaced, which
drives ``--dry-run`` diffs and lets simple revisions be inverted automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from rectifits.adapters.base import HeaderAdapter, Unit

_ABSENT = object()


@dataclass
class Change:
    action: str  # "set" | "delete"
    unit: Unit
    key: str
    old: Any = _ABSENT
    new: Any = _ABSENT
    comment: str | None = None  # comment written with the new value
    old_comment: str | None = None

    def describe(self) -> str:
        def fmt(v):
            return "<absent>" if v is _ABSENT else repr(v)

        where = f"[{self.unit}] " if self.unit not in (0, "/") else ""
        if self.action == "delete":
            return f"- {where}{self.key} = {fmt(self.old)}"
        if self.old is _ABSENT:
            return f"+ {where}{self.key} = {fmt(self.new)}"
        return f"~ {where}{self.key}: {fmt(self.old)} -> {fmt(self.new)}"


@dataclass
class Operations:
    """Header-editing API for revision scripts.

    ``unit`` is an HDU index or EXTNAME for FITS, an object path for HDF5.
    When omitted, the format's default unit (primary HDU / root group) is used.
    """

    adapter: HeaderAdapter
    #: Extra data a revision may need (e.g. a run's metadata.yml), supplied by the caller.
    context: Any = None
    changes: list[Change] = field(default_factory=list)

    # -- reading -----------------------------------------------------------
    def _u(self, unit: Unit | None) -> Unit:
        return self.adapter.default_unit if unit is None else unit

    @property
    def units(self) -> list[Unit]:
        return self.adapter.units()

    def has(self, key: str, unit: Unit | None = None) -> bool:
        return self.adapter.has(key, self._u(unit))

    def get(self, key: str, default: Any = None, unit: Unit | None = None) -> Any:
        return self.adapter.get(key, self._u(unit), default)

    def keys(self, unit: Unit | None = None) -> list[str]:
        return list(self.adapter.keys(self._u(unit)))

    # -- writing -----------------------------------------------------------
    def set(self, key: str, value: Any, comment: str | None = None, unit: Unit | None = None) -> None:
        """Set ``key`` to ``value``; creates it if missing. Keeps the old comment by default."""
        u = self._u(unit)
        old = self.adapter.get(key, u, _ABSENT)
        old_comment = self.adapter.get_comment(key, u) if old is not _ABSENT else None
        if comment is None:
            comment = old_comment
        if old is not _ABSENT and _same(old, value) and comment == old_comment:
            return
        self.adapter.set(key, value, u, comment)
        self.changes.append(Change("set", u, key, old, value, comment, old_comment))

    def set_if_missing(self, key: str, value: Any, comment: str | None = None, unit: Unit | None = None) -> bool:
        """Add ``key`` only if absent. Returns whether it was added."""
        if self.has(key, unit):
            return False
        self.set(key, value, comment, unit)
        return True

    def delete(self, key: str, unit: Unit | None = None, missing_ok: bool = True) -> None:
        u = self._u(unit)
        if not self.adapter.has(key, u):
            if missing_ok:
                return
            raise KeyError(f"{key} not in unit {u}")
        old = self.adapter.get(key, u)
        comment = self.adapter.get_comment(key, u)
        self.adapter.delete(key, u)
        self.changes.append(Change("delete", u, key, old, _ABSENT, None, comment))

    def rename(self, old: str, new: str, unit: Unit | None = None, overwrite: bool = False) -> bool:
        """Rename a key, keeping its value and comment. No-op if ``old`` is absent."""
        u = self._u(unit)
        if not self.adapter.has(old, u):
            return False
        if self.adapter.has(new, u) and not overwrite:
            raise KeyError(f"Cannot rename {old} -> {new}: {new} already exists in unit {u}")
        value = self.adapter.get(old, u)
        comment = self.adapter.get_comment(old, u)
        self.set(new, value, comment, unit=u)
        self.delete(old, unit=u)
        return True

    def move(self, key: str, src: Unit, dst: Unit, overwrite: bool = False) -> bool:
        """Move a key between HDUs / groups."""
        if not self.adapter.has(key, src):
            return False
        if self.adapter.has(key, dst) and not overwrite:
            raise KeyError(f"Cannot move {key}: already present in unit {dst}")
        value = self.adapter.get(key, src)
        comment = self.adapter.get_comment(key, src)
        self.set(key, value, comment, unit=dst)
        self.delete(key, unit=src)
        return True

    def transform(self, key: str, fn: Callable[[Any], Any], unit: Unit | None = None) -> bool:
        """Replace a key's value with ``fn(value)``. No-op if absent or unchanged."""
        if not self.has(key, unit):
            return False
        before = len(self.changes)
        self.set(key, fn(self.get(key, unit=unit)), unit=unit)
        return len(self.changes) > before

    def history(self, text: str, unit: Unit | None = None) -> None:
        """Append a FITS HISTORY card (ignored by backends without one)."""
        add = getattr(self.adapter, "add_history", None)
        if add:
            add(text, self._u(unit))

    # -- inversion ---------------------------------------------------------
    def revert(self, changes: list[Change]) -> None:
        """Undo a list of recorded changes, newest first.

        Values and comments are restored; a key's position in the header may differ.
        Edits made directly through ``op.adapter`` are not recorded and cannot be undone.
        """
        for ch in reversed(changes):
            if ch.old is _ABSENT:
                self.delete(ch.key, unit=ch.unit)
            else:
                self.set(ch.key, ch.old, ch.old_comment or "", unit=ch.unit)


def _same(a: Any, b: Any) -> bool:
    try:
        return type(a) is type(b) and bool(a == b)
    except Exception:
        return False
