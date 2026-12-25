"""Ready-made fixes for header problems that come up again and again.

Every helper takes ``op`` first and is usable from Python revisions
(``helpers.normalize_date(op, "DATE-OBS")``) and from YAML
(``- helper: {name: normalize_date, key: DATE-OBS}``).

This set is a starting point; grow it from the errors real data shows.
"""

from __future__ import annotations

import math
import re
from typing import Any

from rectifits.adapters.base import Unit
from rectifits.ops import Operations

__all__ = [
    "normalize_date",
    "to_number",
    "to_bool",
    "strip_strings",
    "rename_many",
    "normalize_unit",
    "fits_verify_fix",
]

_DMY_SLASH = re.compile(r"^(\d{2})/(\d{2})/(\d{2})$")           # old FITS dd/mm/yy
_YMD_SLASH = re.compile(r"^(\d{4})/(\d{2})/(\d{2})(.*)$")
_SPACE_TIME = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}(?:\.\d+)?)$")


def _iso_date(value: str) -> str:
    v = value.strip()
    if m := _DMY_SLASH.match(v):
        d, mo, y = m.groups()
        year = int(y) + (1900 if int(y) >= 50 else 2000)  # FITS standard's 1900s rule, widened
        return f"{year:04d}-{mo}-{d}"
    if m := _YMD_SLASH.match(v):
        y, mo, d, rest = m.groups()
        v = f"{y}-{mo}-{d}{rest}"
    if m := _SPACE_TIME.match(v):
        v = f"{m.group(1)}T{m.group(2)}"
    if v.endswith("Z"):
        v = v[:-1]
    return v


def normalize_date(op: Operations, key: str = "DATE-OBS", unit: Unit | None = None) -> bool:
    """Rewrite a date into FITS ISO-8601 form (``YYYY-MM-DD[Thh:mm:ss[.s]]``).

    Handles ``dd/mm/yy``, ``YYYY/MM/DD``, a space instead of ``T``, and a trailing ``Z``.
    """
    return op.transform(key, lambda v: _iso_date(v) if isinstance(v, str) else v, unit=unit)


def to_number(op: Operations, key: str, unit: Unit | None = None) -> bool:
    """Turn a numeric value stored as a string (``'12.5'``) into int or float.

    Left alone: text that isn't a number, ``'1_000'`` (Python's notation, not data), and
    ``'nan'`` or ``'inf'`` in FITS headers, which can't hold them as numbers.
    """

    def conv(v: Any) -> Any:
        if not isinstance(v, str):
            return v
        s = v.strip()
        if "_" in s:
            return v
        try:
            return int(s)
        except ValueError:
            pass
        try:
            number = float(s.replace("D", "E").replace("d", "e"))  # Fortran exponents
        except ValueError:
            return v
        return number if math.isfinite(number) or op.adapter.supports_nan else v

    return op.transform(key, conv, unit=unit)


_TRUE = {"true", "t", "yes", "y", "1"}
_FALSE = {"false", "f", "no", "n", "0"}


def to_bool(op: Operations, key: str, unit: Unit | None = None) -> bool:
    """Turn a boolean stored as a string (``'True'``, ``'F'``, ``'yes'``…) into a real bool.

    Anything else is left alone.
    """

    def conv(v: Any) -> Any:
        if isinstance(v, str):
            s = v.strip().lower()
            if s in _TRUE:
                return True
            if s in _FALSE:
                return False
        return v

    return op.transform(key, conv, unit=unit)


def strip_strings(op: Operations, unit: Unit | None = None, keys: list[str] | None = None) -> int:
    """Strip leading/trailing whitespace from string values. Returns how many changed."""
    n = 0
    for k in keys or op.keys(unit):
        n += op.transform(k, lambda v: v.strip() if isinstance(v, str) else v, unit=unit)
    return n


def rename_many(op: Operations, mapping: dict[str, str], unit: Unit | None = None) -> int:
    """Apply several renames; keys not present are skipped."""
    return sum(op.rename(old, new, unit=unit) for old, new in mapping.items())


def normalize_unit(op: Operations, key: str = "BUNIT", unit: Unit | None = None) -> bool:
    """Rewrite a unit string into the form astropy writes for FITS (``'degrees'`` → ``'deg'``).

    A plural that astropy doesn't know is read as its singular. Leaves the value alone if
    astropy cannot parse it.
    """
    import astropy.units as u

    def conv(v: Any) -> Any:
        if not isinstance(v, str) or not v.strip():
            return v
        text = v.strip()
        for name in (text, text[:-1] if text.isalpha() and len(text) > 3 and text.endswith("s") else None):
            if name:
                try:
                    return u.Unit(name, parse_strict="raise").to_string("fits")
                except (ValueError, TypeError):
                    pass
        return v

    return op.transform(key, conv, unit=unit)


def fits_verify_fix(op: Operations) -> list[str]:
    """Run astropy's verify-and-fix on every HDU, recording what it changed.

    Returns astropy's messages about what it fixed. FITS only.
    """
    import warnings

    from rectifits.adapters.fits import FitsAdapter
    from rectifits.ops import _ABSENT, UNPARSABLE, Change

    if not isinstance(op.adapter, FitsAdapter):
        raise TypeError("fits_verify_fix needs a FITS file")
    hdul = op.adapter.hdul
    originals = [h.header.copy() for h in hdul]  # for undoing
    before = [{k: v for k, v, _ in op.adapter.cards(i)} for i in range(len(hdul))]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        hdul.verify("fix+warn")
    for i in range(len(hdul)):
        fixed = [Change("verify_fix", i, k, before[i].get(k, _ABSENT), v) for k, v, _ in op.adapter.cards(i)
                 if before[i].get(k, _ABSENT) is _ABSENT or before[i][k] != v]
        if fixed:
            fixed[0].card = originals[i]
            op.changes.extend(fixed)
            op.adapter.header(i)  # marks it as changed
    return [str(w.message) for w in caught]
