"""FITS backend, built on astropy.io.fits.

Units are HDU indices (``0`` is the primary HDU) or EXTNAME strings.
Keys longer than 8 characters are written as HIERARCH cards by astropy.
"""

from __future__ import annotations

import copy
import gzip
import os
import re
import shutil
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from astropy import log
from astropy.io import fits
from astropy.io.fits.verify import VerifyError, VerifyWarning
from astropy.utils.exceptions import AstropyUserWarning

from rectifits.adapters.base import UNPARSABLE, HeaderAdapter, Unit, check_replaceable

DEFAULT_STAMP_KEY = "RECTREV"
STAMP_COMMENT = "rectifits header revision"

# Structural keywords a migration must never touch: changing them corrupts the file.
PROTECTED = {
    "SIMPLE", "XTENSION", "BITPIX", "NAXIS", "EXTEND", "PCOUNT", "GCOUNT",
    "TFIELDS", "GROUPS", "END",
}


def _bare(key: str) -> str:
    """Key without a leading 'HIERARCH ' (astropy's Card.keyword form)."""
    k = key.strip()
    return k[9:].strip() if k.upper().startswith("HIERARCH ") else k


_STANDARD = re.compile(r"[A-Z0-9_-]{1,8}")


def _card_name(key: str) -> str:
    """Name to build a Card with: standard keywords as-is, anything else as HIERARCH
    (so lower case and spaces are kept rather than silently upper-cased)."""
    k = _bare(key)
    return k if _STANDARD.fullmatch(k) else f"HIERARCH {k}"


def _is_protected(key: str) -> bool:
    k = key.upper()
    if k in PROTECTED:
        return True
    # NAXISn, TFORMn, TBCOLn define data layout.
    for prefix in ("NAXIS", "TFORM", "TBCOL"):
        if k.startswith(prefix) and k[len(prefix):].isdigit():
            return True
    return False


def _value(card: fits.Card) -> Any:
    """A card's value; one broken card shouldn't make the rest of the header unreadable."""
    try:
        return card.value
    except VerifyError:
        return UNPARSABLE


class FitsAdapter(HeaderAdapter):
    default_unit: Unit = 0
    supports_nan = False
    case_sensitive = False

    def __init__(self, path: Path, writable: bool, stamp_key: str | None = None):
        super().__init__(path, writable)
        self.stamp_key = stamp_key or DEFAULT_STAMP_KEY
        # Always open read-only. Edits happen in memory; commit() writes a new file
        # next to the original and atomically renames it into place, so a failed
        # migration never leaves a half-edited file behind.
        # TODO: in-place fast path when header padding allows (large files).
        # Writing needs the data in memory: astropy can't write memory-mapped images
        # that carry BZERO/BSCALE/BLANK. Read-only use (dry runs) stays memory-mapped.
        self._hdul = fits.open(self.path, mode="readonly", memmap=not writable)
        self._owned = True
        self._touched: set[int] = set()

    @classmethod
    def from_hdulist(cls, hdul: fits.HDUList, stamp_key: str | None = None) -> FitsAdapter:
        """Wrap an HDUList the caller already has. Edits go straight into its headers;
        the adapter never writes to disk and never closes the HDUList."""
        self = cls.__new__(cls)
        filename = hdul.filename()
        HeaderAdapter.__init__(self, Path(filename) if filename else None, writable=False)
        self.stamp_key = stamp_key or DEFAULT_STAMP_KEY
        self._hdul = hdul
        self._owned = False
        self._touched = set()
        return self

    # -- helpers -----------------------------------------------------------
    def _index(self, unit: Unit) -> int:
        if isinstance(unit, int):
            if not 0 <= unit < len(self._hdul):
                raise KeyError(f"{self.path.name if self.path else 'HDUList'}: no HDU {unit}")
            return unit
        return self._hdul.index_of(unit)

    def header(self, unit: Unit = 0) -> fits.Header:
        """Direct access to an astropy Header, for edge cases the op API lacks. Edits made
        through it don't show in dry runs and can't be undone. Its checksum, if it has one,
        is refreshed on commit, since the caller may have changed it."""
        self._touched.add(self._index(unit))
        return self._header(unit)

    def _header(self, unit: Unit) -> fits.Header:
        return self._hdul[self._index(unit)].header

    @property
    def hdul(self) -> fits.HDUList:
        return self._hdul

    # -- HeaderAdapter -----------------------------------------------------
    def units(self) -> list[Unit]:
        return list(range(len(self._hdul)))

    def has(self, key: str, unit: Unit) -> bool:
        return key in self._header(unit)

    def get(self, key: str, unit: Unit, default: Any = None) -> Any:
        return self._header(unit).get(key, default)

    def get_comment(self, key: str, unit: Unit) -> str | None:
        h = self._header(unit)
        return h.comments[key] if key in h else None

    def set(self, key: str, value: Any, unit: Unit, comment: str | None = None) -> None:
        if _is_protected(key):
            raise PermissionError(f"Refusing to modify structural keyword {key!r}")
        idx = self._index(unit)
        with warnings.catch_warnings():
            # astropy warns when it switches a long key to HIERARCH; that is expected.
            warnings.simplefilter("ignore", VerifyWarning)
            if comment is None:
                self._hdul[idx].header[key] = value
            else:
                self._hdul[idx].header[key] = (value, comment)
        self._touched.add(idx)

    def delete(self, key: str, unit: Unit) -> None:
        if _is_protected(key):
            raise PermissionError(f"Refusing to delete structural keyword {key!r}")
        idx = self._index(unit)
        del self._hdul[idx].header[key]
        self._touched.add(idx)

    def _occurrences(self, key: str, unit: Unit) -> list[int]:
        want = _bare(key).upper()
        return [i for i, c in enumerate(self._header(unit).cards) if c.keyword.upper() == want]

    def get_all(self, key: str, unit: Unit) -> list[Any]:
        h = self._header(unit)
        return [h.cards[i].value for i in self._occurrences(key, unit)]

    def rename_key(self, old: str, new: str, unit: Unit, nth: int = 0) -> int:
        for k in (old, new):
            if _is_protected(_bare(k)):
                raise PermissionError(f"Refusing to rename structural keyword {k!r}")
        idx = self._index(unit)
        h = self._hdul[idx].header
        occ = self._occurrences(old, unit)
        try:
            i = occ[nth]
        except IndexError:
            raise KeyError(f"{old!r} has {len(occ)} occurrence(s); no occurrence {nth}") from None
        card = h.cards[i]
        del h[i]
        # astropy warns when a keyword is duplicated; duplicates are deliberate here.
        with warnings.catch_warnings(), log.log_to_list():
            warnings.simplefilter("ignore", AstropyUserWarning)
            h.insert(i, fits.Card(_card_name(new), card.value, card.comment))
        self._touched.add(idx)
        return self._occurrences(new, unit).index(i)

    def cards(self, unit: Unit) -> list[tuple[str, Any, str | None]]:
        return [(c.keyword, _value(c), c.comment) for c in self._header(unit).cards
                if c.keyword not in ("COMMENT", "HISTORY", "")]

    def _nth_index(self, key: str, unit: Unit, nth: int) -> int:
        occ = self._occurrences(key, unit)
        try:
            return occ[nth]
        except IndexError:
            raise KeyError(f"{key!r} has {len(occ)} occurrence(s); no occurrence {nth}") from None

    def set_comment(self, key: str, comment: str, unit: Unit, nth: int = 0) -> None:
        idx = self._index(unit)
        i = self._nth_index(key, unit, nth)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", VerifyWarning)  # long comments are truncated
            self._hdul[idx].header.comments[i] = comment
        self._touched.add(idx)

    def insert_after(self, anchor: str, nth: int, key: str, value: Any, comment: str | None,
                     unit: Unit) -> int:
        if _is_protected(_bare(key)):
            raise PermissionError(f"Refusing to add structural keyword {key!r}")
        idx = self._index(unit)
        i = self._nth_index(anchor, unit, nth)
        card = fits.Card(_card_name(key), value, comment or "")
        with warnings.catch_warnings(), log.log_to_list():
            warnings.simplefilter("ignore", AstropyUserWarning)
            self._hdul[idx].header.insert(i + 1, card)
        self._touched.add(idx)
        return i + 1

    def delete_card(self, key: str, unit: Unit, nth: int = 0) -> tuple[int | None, str, Any]:
        if _is_protected(_bare(key)):
            raise PermissionError(f"Refusing to delete structural keyword {key!r}")
        idx = self._index(unit)
        h = self._hdul[idx].header
        i = self._nth_index(key, unit, nth)
        card = h.cards[i]
        original = copy.copy(card)  # first: ``image`` repairs a broken card
        image = card.image
        del h[i]
        self._touched.add(idx)
        return i, image, original

    def delete_at(self, position: int, key: str, unit: Unit) -> None:
        idx = self._index(unit)
        occ = self._occurrences(key, unit)
        # Edits made directly in the header may have moved the card.
        del self._hdul[idx].header[position if position in occ else occ[-1]]
        self._touched.add(idx)

    def insert_card(self, position: int | None, card: Any, unit: Unit) -> int:
        idx = self._index(unit)
        h = self._hdul[idx].header
        c = card if isinstance(card, fits.Card) else fits.Card.fromstring(card)
        with warnings.catch_warnings(), log.log_to_list():
            warnings.simplefilter("ignore", AstropyUserWarning)
            if position is None:
                h.append(c, end=True)
            else:
                h.insert(position, c)
        self._touched.add(idx)
        return len(h.cards) - 1 if position is None else position

    def parse_card(self, text: str) -> tuple[Any, str, str]:
        card = fits.Card.fromstring(text.ljust(80 * max(1, -(-len(text) // 80))))
        return card, card.keyword, card.comment or ""

    def card_index(self, key: str, unit: Unit, nth: int = 0) -> int:
        return self._nth_index(key, unit, nth)

    def keys(self, unit: Unit) -> Iterator[str]:
        return iter(k for k in self._header(unit).keys() if k not in ("COMMENT", "HISTORY", ""))

    def commentary(self, kind: str, unit: Unit) -> list[str]:
        return [str(c.value) for c in self._header(unit).cards if c.keyword == kind.upper()]

    def add_commentary(self, kind: str, text: str, unit: Unit) -> None:
        kind = kind.upper()
        idx = self._index(unit)
        h = self._hdul[idx].header
        if kind == "HISTORY":
            h.add_history(text)
        elif kind == "COMMENT":
            h.add_comment(text)
        else:
            raise ValueError(f"not a commentary keyword: {kind}")
        self._touched.add(idx)

    def delete_commentary(self, kind: str, text: str, unit: Unit) -> int | None:
        kind = kind.upper()
        idx = self._index(unit)
        h = self._hdul[idx].header
        for i in range(len(h.cards) - 1, -1, -1):
            c = h.cards[i]
            if c.keyword == kind and str(c.value) == text:
                del h[i]
                self._touched.add(idx)
                return i
        return None

    def insert_commentary(self, kind: str, text: str, position: int, unit: Unit) -> None:
        idx = self._index(unit)
        self._hdul[idx].header.insert(position, fits.Card(kind.upper(), text))
        self._touched.add(idx)

    def restore_header(self, header: fits.Header, unit: Unit) -> None:
        """Put back every card of ``header``, a copy taken earlier."""
        idx = self._index(unit)
        h = self._hdul[idx].header
        with warnings.catch_warnings(), log.log_to_list():
            warnings.simplefilter("ignore", AstropyUserWarning)
            h.clear()
            for card in header.cards:
                h.append(card, end=True)
        self._touched.add(idx)

    def add_history(self, text: str, unit: Unit = 0) -> None:
        self.add_commentary("HISTORY", text, unit)

    def read_stamp(self) -> str | None:
        value = self._hdul[0].header.get(self.stamp_key)
        return str(value) if value not in (None, "") else None

    def write_stamp(self, revision: str | None) -> None:
        h = self._hdul[0].header
        if revision is None:
            h.remove(self.stamp_key, ignore_missing=True)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", VerifyWarning)
                h[self.stamp_key] = (revision, STAMP_COMMENT)
        self._touched.add(0)

    def commit(self) -> None:
        if not self.writable:
            raise RuntimeError("commit() on a read-only adapter")
        path = self._own_path()
        check_replaceable(path)
        # Refresh CHECKSUM/DATASUM where they existed, so edited files still verify.
        for idx in self._touched:
            h = self._hdul[idx].header
            if "CHECKSUM" in h or "DATASUM" in h:
                self._hdul[idx].add_checksum()
        tmp = path.with_name(f".{path.name}.rectifits-tmp")
        try:
            with open(path, "rb") as f:
                gzipped = f.read(2) == b"\x1f\x8b"
            with open(tmp, "wb") as f:
                if gzipped:  # astropy would go by the temporary file's name, and not compress
                    with gzip.GzipFile(path.name.removesuffix(".gz"), "wb", fileobj=f) as z:
                        self._hdul.writeto(z, output_verify="silentfix")
                else:
                    self._hdul.writeto(f, output_verify="silentfix")
                f.flush()
                os.fsync(f.fileno())
            shutil.copymode(path, tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def close(self) -> None:
        if self._owned:
            self._hdul.close()
