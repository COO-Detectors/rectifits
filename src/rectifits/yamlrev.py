"""Declarative YAML revisions.

Each step is a one-key mapping. Every step accepts an optional ``unit``
(HDU index / EXTNAME, or HDF5 path).

- ``rename: {from: OLD, to: NEW}``
- ``set: {key: K, value: V, comment: "...", if_missing: false}``
- ``delete: {key: K}``
- ``move: {key: K, from: 0, to: SCI}``
- ``helper: {name: normalize_date, key: DATE-OBS, ...kwargs}`` – any function in
  ``rectifits.helpers`` taking ``(op, **kwargs)``
- ``history: {text: "..."}``

Revisions made only of ``rename``, ``move`` and ``history`` steps invert
automatically, so their ``downgrade`` can be omitted. Not with ``overwrite: true``: the
value that was replaced can't be brought back.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rectifits.ops import Operations
from rectifits.revision import RevisionError


class YamlRevisionError(RevisionError):
    pass


#: Step -> (required arguments, optional arguments); None: any (passed to the helper).
_STEPS: dict[str, tuple[set[str], set[str] | None]] = {
    "rename": ({"from", "to"}, {"unit", "overwrite"}),
    "set": ({"key", "value"}, {"unit", "comment", "if_missing"}),
    "delete": ({"key"}, {"unit"}),
    "move": ({"key", "from", "to"}, {"overwrite"}),
    "helper": ({"name"}, None),
    "history": ({"text"}, {"unit"}),
}


def _one(step: dict, path: Path) -> tuple[str, dict]:
    if not isinstance(step, dict) or len(step) != 1:
        raise YamlRevisionError(f"{path.name}: each step must be a one-key mapping, got {step!r}")
    (name, args), = step.items()
    if name not in _STEPS:
        raise YamlRevisionError(f"{path.name}: unknown step {name!r}; expected one of {sorted(_STEPS)}")
    args = args or {}
    if not isinstance(args, dict):
        raise YamlRevisionError(f"{path.name}: {name} needs a mapping of arguments, got {args!r}")
    required, optional = _STEPS[name]
    if missing := required - set(args):
        raise YamlRevisionError(f"{path.name}: {name} needs {sorted(missing)}, got {args!r}")
    if optional is not None and (unknown := set(args) - required - optional):
        raise YamlRevisionError(f"{path.name}: {name} has no argument {sorted(map(str, unknown))}")
    if name == "helper":
        from rectifits import helpers

        if args["name"] not in helpers.__all__:
            raise YamlRevisionError(f"{path.name}: unknown helper {args['name']!r}; "
                                    f"expected one of {sorted(helpers.__all__)}")
    return name, dict(args)


def compile_steps(steps: list[dict], path: Path):
    if not isinstance(steps, list):
        raise YamlRevisionError(f"{path.name}: expected a list of steps, got {steps!r}")
    parsed = [_one(s, path) for s in steps]

    def run(op: Operations) -> None:
        for name, args in parsed:
            a = dict(args)
            unit = a.pop("unit", None) if name != "move" else None
            if name == "rename":
                op.rename(a["from"], a["to"], unit=unit, overwrite=a.get("overwrite", False))
            elif name == "set":
                fn = op.set_if_missing if a.get("if_missing") else op.set
                fn(a["key"], a["value"], a.get("comment"), unit=unit)
            elif name == "delete":
                op.delete(a["key"], unit=unit)
            elif name == "move":
                op.move(a["key"], a["from"], a["to"], overwrite=a.get("overwrite", False))
            elif name == "history":
                op.history(a["text"], unit=unit)
            elif name == "helper":
                from rectifits import helpers

                fn = getattr(helpers, a.pop("name"))
                if unit is not None:
                    a["unit"] = unit
                fn(op, **a)

    return run


def invert_steps(steps: list[dict]) -> list[dict] | None:
    """Return inverse steps, or None if any step cannot be inverted."""
    out: list[dict[str, Any]] = []
    for step in reversed(steps):
        (name, a), = step.items()
        a = dict(a or {})
        unit = {"unit": a["unit"]} if "unit" in a else {}
        if a.get("overwrite"):
            return None  # the overwritten value is lost
        if name == "rename":
            out.append({"rename": {"from": a["to"], "to": a["from"], **unit}})
        elif name == "move":
            out.append({"move": {"key": a["key"], "from": a["to"], "to": a["from"]}})
        elif name == "set" and a.get("if_missing"):
            # Not exact: also removes the key from files that already had it.
            return None
        elif name == "history":
            continue
        else:
            return None
    return out
