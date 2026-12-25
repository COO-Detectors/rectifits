"""The ``op`` object handed to every revision's ``upgrade(op)`` / ``downgrade(op)``.

Every change is recorded in ``op.changes`` with the value it replaced, which
drives ``--dry-run`` diffs and lets a failed migration be rolled back.

Legacy keys and deprecation
---------------------------
Some keys are read by downstream code, so their original cards must survive. A
revision package lists them (``LEGACY_KEYS``); for those keys:

- ``op.rename(K, NEW)`` keeps ``K`` and adds ``NEW`` right after it
- ``op.set(K, v)`` with a new value keeps ``K`` and puts ``v`` in ``FIX K``
  (``HIERARCH FIX <K>``) right after it; ``op.get(K)`` then returns the fixed value
- ``op.delete(K)`` only marks ``K`` deprecated
- a case-only rename is skipped (FITS keywords are case-insensitive)

In each case the original card's comment becomes a machine-readable marker,
``DEPRECATED[<revision>]: use <replacement> | <original comment>``; undoing the
deprecation puts the original comment back. Any revision can mark a card the same
way with ``op.deprecate``. A later revision removes them with ``op.drop_deprecated``,
which archives the exact cards in HISTORY, so its downgrade can call
``op.restore_dropped`` to bring them back.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from rectifits.adapters.base import UNPARSABLE, HeaderAdapter, Unit

_ABSENT = object()

#: Namespace for corrected copies of legacy keys: ``HIERARCH FIX <KEY>``.
FIX_PREFIX = "FIX"
#: Comment marker on deprecated cards.
# FITS cuts long comments at the card's end, so a marker may lose any tail, even the
# closing bracket: everything after "DEPRECATED[" is optional.
DEPRECATED_RE = re.compile(
    r"^DEPRECATED\[(?P<rev>[^\]]*)(?:\]:?\s*(?P<note>.*?)(?:\s\|\s?(?P<orig>.*))?)?$"
)
#: HISTORY lines archiving dropped cards: ``RFDROP <rev> <id> <i>/<n> |<chunk>|``.
_ARCHIVE_RE = re.compile(
    r"^RFDROP (?P<rev>\S+) (?P<id>\d+) (?P<i>\d+)/(?P<n>\d+)(?: @(?P<pos>\d+))? \|(?P<chunk>.*)\|$"
)
_HISTORY_WIDTH = 72  # longer HISTORY text would be split over several cards by astropy


@dataclass
class Change:
    # "set" | "delete" | "rename" | "comment" | "delete_card" | "insert_card"
    # | "add_commentary" | "delete_commentary"
    action: str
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
    # For undoing: where a card was inserted or removed (None: the format has no positions),
    # and what was removed (a card, or for "verify_fix" the whole header).
    position: int | None = None
    card: Any = None

    def describe(self) -> str:
        def fmt(v):
            return "<absent>" if v is _ABSENT else repr(v)

        where = f"[{self.unit}] " if self.unit not in (0, "/") else ""
        if self.action == "rename":
            which = f" (occurrence {self.nth})" if self.nth not in (0,) else ""
            return f"> {where}{self.key}{which} -> {self.new_key}"
        if self.action == "comment":
            return f"~ {where}{self.key} comment: {self.old_comment or ''!r} -> {self.comment or ''!r}"
        if self.action == "delete_card":
            return f"- {where}{self.key} (card: {str(self.old).strip()})"
        if self.action == "insert_card":
            return f"+ {where}{self.key} (card: {str(self.new).strip()})"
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
class Deprecation:
    key: str
    nth: int  # occurrence among cards called ``key``
    revision: str  # revision that deprecated it
    note: str  # e.g. "use ARC integrate_illum_ms"
    value: Any
    original_comment: str = ""  # the comment the card had before it was deprecated

    @property
    def replacement(self) -> str | None:
        return self.note[4:].strip() if self.note.startswith("use ") else None

    def replaced_by(self, key: str) -> bool:
        """Whether the marker names ``key`` as the replacement. FITS cuts comments at the
        end of the 80-character card, so a written marker may hold only the start of
        the name (``use ARC integrate_illum`` for ``ARC integrate_illum_ms``)."""
        return comment_matches(self.replacement, _bare(key))


@dataclass
class Operations:
    """Header-editing API for revision scripts.

    ``unit`` is an HDU index or EXTNAME for FITS, an object path for HDF5.
    When omitted, the format's default unit (primary HDU / root group) is used.
    """

    adapter: HeaderAdapter
    #: Extra data a revision may need (e.g. a run's metadata.yml), supplied by the caller.
    context: Any = None
    #: Keys downstream code reads: never removed or changed, only deprecated (see module doc).
    legacy: frozenset[str] = frozenset()
    #: Id of the revision currently running (set by the runner); used in deprecation markers.
    revision: str | None = None
    changes: list[Change] = field(default_factory=list)

    def __post_init__(self):
        self.legacy = frozenset(_bare(k).upper() for k in self.legacy)

    # -- reading -----------------------------------------------------------
    def _u(self, unit: Unit | None) -> Unit:
        return self.adapter.default_unit if unit is None else unit

    @property
    def units(self) -> list[Unit]:
        return self.adapter.units()

    def is_legacy(self, key: str) -> bool:
        return _bare(key).upper() in self.legacy

    @staticmethod
    def fix_key(key: str) -> str:
        """Name of the corrected copy of legacy key ``key``."""
        return f"{FIX_PREFIX} {_bare(key).upper()}"

    def has(self, key: str, unit: Unit | None = None) -> bool:
        return self.adapter.has(key, self._u(unit))

    def get(self, key: str, default: Any = None, unit: Unit | None = None) -> Any:
        """Value of ``key``. For a legacy key with a ``FIX`` copy, the fixed value."""
        u = self._u(unit)
        if self.is_legacy(key):
            fixed = self.adapter.get(self.fix_key(key), u, _ABSENT)
            if fixed is not _ABSENT:
                return fixed
        return self.adapter.get(key, u, default)

    def get_raw(self, key: str, default: Any = None, unit: Unit | None = None) -> Any:
        """Value as written in the card, ignoring any ``FIX`` copy."""
        return self.adapter.get(key, self._u(unit), default)

    def keys(self, unit: Unit | None = None) -> list[str]:
        return list(self.adapter.keys(self._u(unit)))

    def get_all(self, key: str, unit: Unit | None = None) -> list[Any]:
        """Values of every card called ``key``, in header order (FITS allows duplicates)."""
        return self.adapter.get_all(key, self._u(unit))

    # -- writing -----------------------------------------------------------
    def set(self, key: str, value: Any, comment: str | None = None, unit: Unit | None = None) -> None:
        """Set ``key`` to ``value``; creates it if missing. Keeps the old comment by default.
        ``value`` may equal the old one, to set only the comment.

        Legacy key with a different value: the original card stays and the value goes to
        ``FIX <KEY>``. Setting a legacy key back to its original value removes the
        ``FIX`` copy and the deprecation marker, and puts the original comment back whatever
        ``comment`` says (that is how downgrades undo a fix).
        """
        u = self._u(unit)
        if self.is_legacy(key) and self.adapter.has(key, u):
            raw = self.adapter.get(key, u)
            fix = self.fix_key(key)
            if _same(raw, value):
                if self.adapter.has(fix, u):
                    self._delete(fix, u)
                    self._undeprecate(key, u, replacement=fix)
                elif comment is not None:
                    self.set_comment(key, comment, u)
                return
            if self.adapter.has(fix, u):
                self._set(fix, value, comment, u)
            else:
                if comment is None:
                    comment = self._original_comment(key, u, 0)
                self._insert_after(key, 0, fix, value, comment, u)
            self.deprecate(key, replacement=fix, unit=u)
            return
        self._set(key, value, comment, u)

    def get_comment(self, key: str, unit: Unit | None = None, nth: int = 0) -> str | None:
        """A card's comment (None if the key is absent). For a deprecated card this is
        the full marker; :meth:`deprecated` gives the original comment."""
        u = self._u(unit)
        cards = self._named(key, u)
        return cards[nth][2] if len(cards) > nth else None

    def comment_is(self, key: str, text: str, unit: Unit | None = None, nth: int = 0) -> bool:
        """Whether ``key``'s comment is ``text``, allowing for FITS having cut it at the
        end of the card. Use this in downgrades to recognise cards a revision wrote."""
        return comment_matches(self.get_comment(key, unit, nth), text)

    def set_comment(self, key: str, comment: str, unit: Unit | None = None, nth: int = 0) -> bool:
        """Set a card's comment. On a deprecated card the marker is kept and ``comment``
        becomes the original comment stored after its ``|``. Returns False if absent."""
        u = self._u(unit)
        if self.get_comment(key, u, nth) is None and not self.adapter.has(key, u):
            return False
        dep = self._deprecation(key, u, nth)
        if dep is not None:
            marker = f"DEPRECATED[{dep.revision}]: {dep.note}".rstrip(": ").rstrip()
            comment = f"{marker} | {comment}" if comment else marker
        self._set_comment(key, comment, u, nth)
        return True

    def set_if_missing(self, key: str, value: Any, comment: str | None = None, unit: Unit | None = None) -> bool:
        """Add ``key`` only if absent. Returns whether it was added."""
        if self.has(key, unit):
            return False
        self.set(key, value, comment, unit)
        return True

    def delete(self, key: str, unit: Unit | None = None, missing_ok: bool = True, force: bool = False) -> None:
        """Remove ``key``. A legacy key is kept and marked deprecated instead, unless
        ``force`` (for a downgrade removing a legacy-named card its upgrade created)."""
        u = self._u(unit)
        if not self.adapter.has(key, u):
            if missing_ok:
                return
            raise KeyError(f"{key} not in unit {u}")
        if self.is_legacy(key) and not force:
            self.deprecate(key, reason="obsolete", unit=u)
            return
        self._delete(key, u)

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
        keep both (``duplicate_ok``; FITS only). Overwriting a legacy ``new`` keeps its
        card and puts the value in ``FIX <NEW>``, as :meth:`set` does.

        Legacy ``old``: the original card stays (marked deprecated) and ``new`` is added
        after it. Renaming back onto a legacy card that was deprecated in favour of
        ``old`` removes ``old`` and the marker (that is how downgrades undo it).
        """
        u = self._u(unit)
        values = self.adapter.get_all(old, u)
        if not values:
            return False
        same_name = _bare(old).upper() == _bare(new).upper()

        if self.is_legacy(new) and not same_name and self.adapter.has(new, u):
            # The deprecated card need not be the first of its name (FITS duplicates).
            deps = [d for d in self.deprecated(u)
                    if d.key.upper() == _bare(new).upper() and d.replaced_by(old)]
            if deps:
                self._delete_nth(old, u, nth, len(values))
                self._set_comment(new, deps[0].original_comment, u, deps[0].nth)
                return True

        if self.is_legacy(old) and same_name:
            return False  # lookups are case-insensitive: nothing for readers to gain

        if overwrite and not duplicate_ok and not same_name and self.is_legacy(new) and self.adapter.has(new, u):
            nth_pos = nth if nth >= 0 else len(values) + nth
            value = self.get(old, unit=u) if nth_pos == 0 else values[nth_pos]
            self.set(new, value, self._original_comment(old, u, nth_pos), unit=u)
            if self.is_legacy(old):
                self.deprecate(old, replacement=new, unit=u, nth=nth_pos)
            else:
                self._delete_nth(old, u, nth, len(values))
            return True

        if self.is_legacy(old):
            if self.adapter.has(new, u) and not duplicate_ok:
                if not overwrite:
                    raise KeyError(f"Cannot rename {old} -> {new}: {new} already exists in unit {u}")
                self._delete(new, u)
            nth_pos = nth if nth >= 0 else len(values) + nth
            value = self.get(old, unit=u) if nth_pos == 0 else values[nth_pos]
            comment = self._original_comment(old, u, nth_pos)
            self._insert_after(old, nth_pos, new, value, comment, u)
            self.deprecate(old, replacement=new, unit=u, nth=nth_pos)
            return True

        if not same_name and self.adapter.has(new, u) and not duplicate_ok:
            if not overwrite:
                raise KeyError(f"Cannot rename {old} -> {new}: {new} already exists in unit {u}")
            self._delete(new, u)
        nth_pos = nth if nth >= 0 else len(values) + nth
        # The name as the card spells it (lookups ignore case), so undoing restores that.
        names = [k for k in self.adapter.keys(u) if k.upper() == _bare(old).upper()]
        name = names[nth_pos] if len(names) == len(values) > nth_pos else old
        new_nth = self.adapter.rename_key(old, new, u, nth)
        self.changes.append(Change("rename", u, name, values[nth], values[nth], new_key=new,
                                   nth=nth_pos, new_nth=new_nth))
        return True

    def drop_duplicates(self, key: str, unit: Unit | None = None, nth: int = 0) -> int:
        """Remove every later card called ``key`` whose value equals the first one's
        (FITS headers can repeat a keyword; readers only see the first). Repeats with a
        different value are left alone. ``nth`` compares with, and keeps, that occurrence
        instead of the first. Returns how many cards were removed."""
        u = self._u(unit)
        values = self.adapter.get_all(key, u)
        removed = 0
        for i in range(len(values) - 1, nth, -1):  # back to front: earlier indices stay valid
            if _same(values[i], values[nth]):
                self._drop_card(key, u, i)
                removed += 1
        return removed

    def duplicate(
        self, key: str, before: str | None = None, unit: Unit | None = None, comment: str | None = None,
        nth: int = 0,
    ) -> bool:
        """Insert a copy of ``key``'s first card (or occurrence ``nth``) just before
        ``before`` (or at the end): the inverse of :meth:`drop_duplicates` in a downgrade.
        The copy gets that card's comment unless ``comment`` is given. FITS only."""
        from astropy.io import fits

        u = self._u(unit)
        cards = self._named(key, u)
        if len(cards) <= nth:
            return False
        name, value, own_comment = cards[nth]
        if value is UNPARSABLE:
            raise ValueError(f"cannot copy {name}: its card can't be parsed")
        if len(name) > 8 or name != name.upper():
            name = f"HIERARCH {name}"  # keeps its case, and astropy doesn't warn
        card = fits.Card(name, value, (own_comment if comment is None else comment) or "")
        pos = self.adapter.card_index(before, u) if before and self.adapter.has(before, u) else None
        pos = self.adapter.insert_card(pos, card, u)
        self.changes.append(Change("insert_card", u, card.keyword, new=card.image, position=pos))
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
        current = self.get(key, unit=unit)
        new = fn(current)
        if _same(current, new):
            return False
        self.set(key, new, unit=unit)
        return len(self.changes) > before

    # -- deprecation -------------------------------------------------------
    def deprecate(
        self,
        key: str,
        replacement: str | None = None,
        reason: str | None = None,
        unit: Unit | None = None,
        nth: int = 0,
    ) -> None:
        """Mark a card deprecated without removing it.

        Its comment becomes ``DEPRECATED[<revision>]: use <replacement>`` (or ``: <reason>``),
        which :meth:`deprecated` and :meth:`drop_deprecated` read back.
        """
        u = self._u(unit)
        note = f"use {_bare(replacement)}" if replacement else (reason or "")
        orig = self._original_comment(key, u, nth)
        marker = f"DEPRECATED[{self.revision or '?'}]: {note}".rstrip(": ").rstrip()
        if orig:
            marker += f" | {orig}"
        self._set_comment(key, marker, u, nth)

    def undeprecate(self, key: str, unit: Unit | None = None, nth: int = 0) -> bool:
        """Remove a card's deprecation marker, putting its original comment back
        (the inverse of :meth:`deprecate`). Returns whether there was a marker."""
        u = self._u(unit)
        dep = self._deprecation(key, u, nth)
        if dep is None:
            return False
        self._set_comment(key, dep.original_comment, u, nth)
        return True

    def deprecated(self, unit: Unit | None = None) -> list[Deprecation]:
        """Every card carrying a deprecation marker, in header order."""
        u = self._u(unit)
        out: list[Deprecation] = []
        seen: dict[str, int] = {}
        for key, value, comment in self.adapter.cards(u):
            n = seen.get(key.upper(), 0)
            seen[key.upper()] = n + 1
            m = DEPRECATED_RE.match(comment or "")
            if m:
                out.append(Deprecation(key, n, m["rev"], m["note"] or "", value, m["orig"] or ""))
        return out

    def drop_deprecated(self, revisions: Iterable[str] | None = None, unit: Unit | None = None) -> int:
        """Remove deprecated cards (all, or those deprecated by ``revisions``).

        Each removed card is archived verbatim in HISTORY (``RFDROP ...`` lines), so
        :meth:`restore_dropped` can put it back. Returns how many were removed.
        """
        u = self._u(unit)
        wanted = None if revisions is None else set(revisions)
        targets = [d for d in self.deprecated(u) if wanted is None or d.revision in wanted]
        existing = {int(m["id"]) for t in self.adapter.commentary("HISTORY", u) if (m := _ARCHIVE_RE.match(t))}
        next_id = max(existing, default=-1) + 1
        for d in reversed(targets):  # back to front, so earlier occurrence numbers stay valid
            pos, image = self._drop_card(d.key, u, d.nth)
            body = image.rstrip()
            at = f" @{pos}" if pos is not None else ""
            prefix = f"RFDROP {self.revision or '?'} {next_id} 99/99{at} |"
            size = _HISTORY_WIDTH - len(prefix) - 1
            chunks = [body[i:i + size] for i in range(0, len(body), size)]
            for i, chunk in enumerate(chunks, 1):
                where = at if i == 1 else ""
                self.add_commentary(
                    f"RFDROP {self.revision or '?'} {next_id} {i}/{len(chunks)}{where} |{chunk}|", "HISTORY", u
                )
            next_id += 1
        return len(targets)

    def restore_dropped(
        self, revisions: Iterable[str] | None = None, unit: Unit | None = None, all_revisions: bool = False
    ) -> int:
        """Re-insert cards archived by :meth:`drop_deprecated` at their old positions
        (or just before their replacement, if the position was not recorded).

        By default restores what the *current* revision dropped, so a downgrade only
        needs ``op.restore_dropped()``. ``revisions`` names the dropping revisions
        explicitly; ``all_revisions=True`` restores everything archived.
        """
        u = self._u(unit)
        if revisions is None and not all_revisions:
            revisions = [self.revision] if self.revision else None
        wanted = None if revisions is None else set(revisions)
        groups: dict[tuple[str, int], dict[int, str]] = {}
        lines: dict[tuple[str, int], list[str]] = {}
        positions: dict[tuple[str, int], int] = {}
        for text in self.adapter.commentary("HISTORY", u):
            m = _ARCHIVE_RE.match(text)
            if m and (wanted is None or m["rev"] in wanted):
                g = (m["rev"], int(m["id"]))
                groups.setdefault(g, {})[int(m["i"])] = m["chunk"]
                if m["pos"] is not None:
                    positions[g] = int(m["pos"])
                lines.setdefault(g, []).append(text)
        # drop_deprecated removed cards back to front, numbering them as it went, so
        # re-inserting in reverse numbering order makes every recorded index valid again
        for g in sorted(groups, key=lambda g: g[1], reverse=True):
            image = "".join(groups[g][i] for i in sorted(groups[g]))
            card, keyword, comment = self.adapter.parse_card(image)
            m = DEPRECATED_RE.match(comment)
            note = (m["note"] or "") if m else ""
            replacement = note[4:].strip() if note.startswith("use ") else None
            pos = positions.get(g)
            if pos is None and replacement and self.adapter.has(replacement, u):
                pos = self.adapter.card_index(replacement, u)
            pos = self.adapter.insert_card(pos, card, u)
            self.changes.append(Change("insert_card", u, keyword, new=image, position=pos))
            for text in lines[g]:
                self.delete_commentary(text, "HISTORY", u)
        return len(groups)

    # -- commentary --------------------------------------------------------
    def history(self, text: str, unit: Unit | None = None) -> None:
        """Append a FITS HISTORY card (ignored by backends without one)."""
        self.add_commentary(text, "HISTORY", unit, _quiet=True)

    def commentary(self, kind: str = "COMMENT", unit: Unit | None = None) -> list[str]:
        """Texts of the ``COMMENT`` (or ``HISTORY``) cards in ``unit``."""
        return self.adapter.commentary(kind, self._u(unit))

    def add_commentary(self, text: str, kind: str = "COMMENT", unit: Unit | None = None, _quiet: bool = False) -> None:
        """Append a ``COMMENT`` (or ``HISTORY``) card."""
        u = self._u(unit)
        before = len(self.adapter.commentary(kind, u))
        try:
            self.adapter.add_commentary(kind, text, u)
        except NotImplementedError:
            if _quiet:
                return
            raise
        for written in self.adapter.commentary(kind, u)[before:]:  # FITS splits long text
            self.changes.append(Change("add_commentary", u, kind.upper(), new=written))

    def delete_commentary(self, match, kind: str = "COMMENT", unit: Unit | None = None) -> int:
        """Remove ``COMMENT`` (or ``HISTORY``) cards whose text matches.

        ``match`` is an exact string (surrounding whitespace ignored), a compiled
        regex (``re.search``), or a predicate ``f(text) -> bool``. Returns how many
        cards were removed.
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
            if test(text) and (pos := self.adapter.delete_commentary(kind, text, u)) is not None:
                self.changes.append(Change("delete_commentary", u, kind.upper(), old=text, position=pos))
                n += 1
        return n

    # -- raw primitives (journaled, no legacy logic) ------------------------
    def _named(self, key: str, u: Unit) -> list[tuple[str, Any, str | None]]:
        """Every card called ``key`` (ignoring case, unless the format's names are unique)."""
        if self.adapter.case_sensitive:
            return [c for c in self.adapter.cards(u) if c[0] == key]
        return [c for c in self.adapter.cards(u) if c[0].upper() == _bare(key).upper()]

    def _drop_card(self, key: str, u: Unit, nth: int) -> tuple[int | None, str]:
        """Remove one card, leaving others with the same name. Returns its position and text."""
        pos, text, card = self.adapter.delete_card(key, u, nth)
        self.changes.append(Change("delete_card", u, key, old=text, position=pos, card=card))
        return pos, text

    def _set(self, key: str, value: Any, comment: str | None, u: Unit) -> None:
        old = self.adapter.get(key, u, _ABSENT)
        old_comment = self.adapter.get_comment(key, u) if old is not _ABSENT else None
        if comment is None:
            comment = old_comment
        if old is not _ABSENT and _same(old, value) and comment == old_comment:
            return
        self.adapter.set(key, value, u, comment)
        self.changes.append(Change("set", u, key, old, value, comment, old_comment))

    def _delete(self, key: str, u: Unit) -> None:
        """Remove every card called ``key``."""
        if _bare(key).upper() in ("COMMENT", "HISTORY"):
            self.delete_commentary(lambda text: True, key, u)
            return
        named = self._named(key, u) if self.adapter.has(key, u) else []
        for nth in reversed(range(len(named))):
            _, value, comment = named[nth]
            pos, _, card = self.adapter.delete_card(key, u, nth)
            self.changes.append(Change("delete", u, key, value, old_comment=comment, position=pos, card=card))

    def _delete_nth(self, key: str, u: Unit, nth: int, count: int) -> None:
        """Remove one of the ``count`` cards called ``key``, leaving the others."""
        if count == 1:
            self._delete(key, u)
            return
        self._drop_card(key, u, nth)

    def _insert_after(self, anchor: str, nth: int, key: str, value: Any, comment: str | None, u: Unit) -> None:
        pos = self.adapter.insert_after(anchor, nth, key, value, comment, u)
        self.changes.append(Change("set", u, key, _ABSENT, value, comment, position=pos))

    def _set_comment(self, key: str, comment: str, u: Unit, nth: int = 0) -> None:
        cards = self._named(key, u)
        old = cards[nth][2] if cards else None
        if (old or "") == comment:
            return
        self.adapter.set_comment(key, comment, u, nth)
        self.changes.append(Change("comment", u, key, comment=comment, old_comment=old, nth=nth))

    def _deprecation(self, key: str, u: Unit, nth: int = 0) -> Deprecation | None:
        for d in self.deprecated(u):
            if d.key.upper() == _bare(key).upper() and d.nth == nth:
                return d
        return None

    def _undeprecate(self, key: str, u: Unit, replacement: str) -> None:
        dep = self._deprecation(key, u)
        if dep is not None and dep.replaced_by(replacement):
            self._set_comment(key, dep.original_comment, u)

    def _original_comment(self, key: str, u: Unit, nth: int) -> str | None:
        cards = self._named(key, u)
        comment = cards[nth][2] if cards else None
        m = DEPRECATED_RE.match(comment or "")
        return (m["orig"] or None) if m else comment

    # -- inversion ---------------------------------------------------------
    def revert(self, changes: list[Change]) -> None:
        """Undo a list of recorded changes, newest first.

        Values, comments and positions are restored.
        Edits made directly through ``op.adapter`` are not recorded and cannot be undone.
        """
        for ch in reversed(changes):
            if ch.action == "rename":
                assert ch.new_key is not None
                self.adapter.rename_key(ch.new_key, ch.key, ch.unit, ch.new_nth)
            elif ch.action == "comment":
                self.adapter.set_comment(ch.key, ch.old_comment or "", ch.unit, ch.nth)
            elif ch.action == "verify_fix":
                if ch.card is not None:
                    self.adapter.restore_header(ch.card, ch.unit)
            elif ch.action in ("delete", "delete_card"):
                self.adapter.insert_card(ch.position, ch.card, ch.unit)
            elif ch.action == "add_commentary":
                self.adapter.delete_commentary(ch.key, ch.new, ch.unit)
            elif ch.action == "delete_commentary":
                assert ch.position is not None
                self.adapter.insert_commentary(ch.key, ch.old, ch.position, ch.unit)
            elif ch.action == "insert_card" or ch.old is _ABSENT:
                if ch.position is None:
                    self.adapter.delete(ch.key, ch.unit)
                else:
                    self.adapter.delete_at(ch.position, ch.key, ch.unit)
            else:
                self.adapter.set(ch.key, ch.old, ch.unit, ch.old_comment or "")


def comment_matches(written: str | None, intended: str | None) -> bool:
    """``written`` is ``intended``, possibly cut short when the card was written.
    Case-insensitive; an empty ``written`` never matches."""
    if not written or not intended:
        return False
    w, i = written.rstrip().upper(), intended.upper()
    return w == i or (len(w) >= 2 and i.startswith(w))


def _bare(key: str) -> str:
    k = key.strip()
    return k[9:].strip() if k.upper().startswith("HIERARCH ") else k


def _same(a: Any, b: Any) -> bool:
    try:
        return type(a) is type(b) and bool(a == b)
    except Exception:
        return False
