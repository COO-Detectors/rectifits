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
    action: str  # "set" | "delete" | "add_commentary" | "delete_commentary"
    unit: Unit
    key: str
    old: Any = _ABSENT
    new: Any = _ABSENT
    comment: str | None = None  # comment written with the new value
    old_comment: str | None = None
    # renames: ``key`` -> ``new_key``; ``nth`` is the occurrence among cards named
    # ``key`` before, ``new_nth`` among cards named ``new_key`` after.
    new_key: str | None = None
    nth: int = 0
    new_nth: int = 0

    def describe(self) -> str:
        def fmt(v):
            return "<absent>" if v is _ABSENT else repr(v)

        where = f"[{self.unit}] " if self.unit not in (0, "/") else ""
        if self.action == "rename":
            which = f" (occurrence {self.nth})" if self.nth not in (0,) else ""
            return f"> {where}{self.key}{which} -> {self.new_key}"
        if self.action == "add_commentary":
            return f"+ {where}{self.key} {self.new}"
        if self.action == "delete_commentary":
            return f"- {where}{self.key} {self.old}"
        if self.action == "delete":
            return f"- {where}{self.key} = {fmt(self.old)}"
        if self.old is _ABSENT:
            return f"+ {where}{self.key} = {fmt(self.new)}"
        if _same(self.old, self.new):
            return f"~ {where}{self.key} comment: {self.old_comment or ''!r} -> {self.comment or ''!r}"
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

    def get_all(self, key: str, unit: Unit | None = None) -> list[Any]:
        """Values of every card called ``key``, in header order (FITS allows duplicates)."""
        return self.adapter.get_all(key, self._u(unit))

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

    def rename(
        self,
        old: str,
        new: str,
        unit: Unit | None = None,
        overwrite: bool = False,
        nth: int = 0,
        duplicate_ok: bool = False,
    ) -> bool:
        """Rename a key, keeping its value, comment and (in FITS) its position.

        No-op if ``old`` is absent. ``nth`` picks one of several cards with the same
        name (``-1`` = the last). Renaming to a different case of the same name is
        allowed. If ``new`` already exists: error, or replace it (``overwrite``), or
        keep both (``duplicate_ok``; FITS only).
        """
        u = self._u(unit)
        values = self.adapter.get_all(old, u)
        if not values:
            return False
        same_name = _bare(old).upper() == _bare(new).upper()
        if not same_name and self.adapter.has(new, u) and not duplicate_ok:
            if not overwrite:
                raise KeyError(f"Cannot rename {old} -> {new}: {new} already exists in unit {u}")
            self.delete(new, unit=u)
        new_nth = self.adapter.rename_key(old, new, u, nth)
        nth_pos = nth if nth >= 0 else len(values) + nth
        self.changes.append(Change("rename", u, old, values[nth], values[nth], new_key=new, nth=nth_pos, new_nth=new_nth))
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
        self.add_commentary(text, "HISTORY", unit, _quiet=True)

    def commentary(self, kind: str = "COMMENT", unit: Unit | None = None) -> list[str]:
        """Texts of the ``COMMENT`` (or ``HISTORY``) cards in ``unit``."""
        return self.adapter.commentary(kind, self._u(unit))

    def add_commentary(self, text: str, kind: str = "COMMENT", unit: Unit | None = None, _quiet: bool = False) -> None:
        """Append a ``COMMENT`` (or ``HISTORY``) card."""
        u = self._u(unit)
        try:
            self.adapter.add_commentary(kind, text, u)
        except NotImplementedError:
            if _quiet:
                return
            raise
        self.changes.append(Change("add_commentary", u, kind.upper(), new=text))

    def delete_commentary(self, match, kind: str = "COMMENT", unit: Unit | None = None) -> int:
        """Remove ``COMMENT`` (or ``HISTORY``) cards whose text matches.

        ``match`` is an exact string (surrounding whitespace ignored), a compiled
        regex (``re.search``), or a predicate ``f(text) -> bool``. Returns how many
        cards were removed. Undoing re-adds them at the end of the header.
        """
        if isinstance(match, str):
            want = match.strip()
            test = lambda t: t.strip() == want  # noqa: E731
        elif hasattr(match, "search"):
            test = lambda t: bool(match.search(t))  # noqa: E731
        else:
            test = match
        u = self._u(unit)
        n = 0
        for text in reversed(self.adapter.commentary(kind, u)):
            if test(text) and self.adapter.delete_commentary(kind, text, u):
                self.changes.append(Change("delete_commentary", u, kind.upper(), old=text))
                n += 1
        return n

    # -- inversion ---------------------------------------------------------
    def revert(self, changes: list[Change]) -> None:
        """Undo a list of recorded changes, newest first.

        Values and comments are restored; a key's position in the header may differ.
        Edits made directly through ``op.adapter`` are not recorded and cannot be undone.
        """
        for ch in reversed(changes):
            if ch.action == "rename":
                self.adapter.rename_key(ch.new_key, ch.key, ch.unit, ch.new_nth)
                continue
            if ch.action == "add_commentary":
                self.adapter.delete_commentary(ch.key, ch.new, ch.unit)
                continue
            if ch.action == "delete_commentary":
                self.adapter.add_commentary(ch.key, ch.old, ch.unit)
                continue
            if ch.old is _ABSENT:
                self.delete(ch.key, unit=ch.unit)
            else:
                self.set(ch.key, ch.old, ch.old_comment or "", unit=ch.unit)


def _bare(key: str) -> str:
    k = key.strip()
    return k[9:].strip() if k.upper().startswith("HIERARCH ") else k


def _same(a: Any, b: Any) -> bool:
    try:
        return type(a) is type(b) and bool(a == b)
    except Exception:
        return False
