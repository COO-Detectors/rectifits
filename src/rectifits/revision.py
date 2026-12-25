"""Revision scripts and the revision graph.

A revision is a Python module or a YAML file in the versions directory:

Python::

    revision = "3f9a1c2b7d10"
    down_revision = None          # or "abc...", or ("abc...", "def...") for a merge
    message = "rename DATEOBS"

    def upgrade(op): ...
    def downgrade(op): ...

YAML (see ``rectifits.yamlrev`` for the step vocabulary)::

    revision: 3f9a1c2b7d10
    down_revision: null
    message: rename DATEOBS
    upgrade:
      - rename: {from: DATEOBS, to: DATE-OBS}
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path

import yaml

from rectifits.ops import Operations

Step = Callable[[Operations], None]


class RevisionError(Exception):
    pass


@dataclass
class Revision:
    id: str
    down: tuple[str, ...]
    message: str
    path: Path
    upgrade: Step
    downgrade: Step | None

    @property
    def is_merge(self) -> bool:
        return len(self.down) > 1


def _as_tuple(v) -> tuple[str, ...]:
    if v is None:
        return ()
    if isinstance(v, str):
        return (v,)
    return tuple(v)


def load_python(path: Path) -> Revision:
    spec = importlib.util.spec_from_file_location(f"rectifits_rev_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RevisionError(f"{path.name}: not a Python file")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        rev_id = mod.revision
        up = mod.upgrade
    except AttributeError as e:
        raise RevisionError(f"{path.name}: missing {e.name!r}") from e
    return Revision(
        id=str(rev_id),
        down=_as_tuple(getattr(mod, "down_revision", None)),
        message=str(getattr(mod, "message", "")),
        path=path,
        upgrade=up,
        downgrade=getattr(mod, "downgrade", None),
    )


def load_yaml(path: Path) -> Revision:
    from rectifits.yamlrev import compile_steps, invert_steps

    try:
        doc = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise RevisionError(f"{path.name}: not valid YAML: {e}") from e
    if not isinstance(doc, dict) or "revision" not in doc or "upgrade" not in doc:
        raise RevisionError(f"{path.name}: YAML revisions need 'revision' and 'upgrade'")
    up_steps = doc["upgrade"] or []
    upgrade = compile_steps(up_steps, path)  # first: it checks the steps
    if "downgrade" in doc:
        down = compile_steps(doc["downgrade"] or [], path)
    else:
        inverted = invert_steps(up_steps)
        down = compile_steps(inverted, path) if inverted is not None else None
    return Revision(
        id=str(doc["revision"]),
        down=_as_tuple(doc.get("down_revision")),
        message=str(doc.get("message", "")),
        path=path,
        upgrade=upgrade,
        downgrade=down,
    )


class RevisionGraph:
    def __init__(self, revisions: list[Revision], source: Path | None = None):
        self.source = source  # where the revisions were loaded from, for messages
        self.revs: dict[str, Revision] = {}
        for r in revisions:
            if r.id in self.revs:
                raise RevisionError(f"Duplicate revision id {r.id} ({r.path.name}, {self.revs[r.id].path.name})")
            self.revs[r.id] = r
        for r in revisions:
            for d in r.down:
                if d not in self.revs:
                    raise RevisionError(f"{r.path.name}: down_revision {d} does not exist")
        # Fails loudly on cycles.
        self._order = list(TopologicalSorter({r.id: set(r.down) for r in revisions}).static_order())

    @classmethod
    def from_directory(cls, directory: Path) -> RevisionGraph:
        directory = Path(directory)
        revs = []
        for p in sorted(directory.glob("*")):
            if p.name.startswith(("_", ".")):
                continue
            if p.suffix == ".py":
                revs.append(load_python(p))
            elif p.suffix in (".yaml", ".yml"):
                revs.append(load_yaml(p))
        return cls(revs, source=directory)

    # -- queries -----------------------------------------------------------
    @property
    def heads(self) -> list[str]:
        children = {d for r in self.revs.values() for d in r.down}
        return [rid for rid in self._order if rid not in children]

    @property
    def bases(self) -> list[str]:
        return [rid for rid in self._order if not self.revs[rid].down]

    def ancestors(self, rev: str | None) -> set[str]:
        """``rev`` and everything it descends from. ``None`` means base (empty)."""
        if rev is None:
            return set()
        out, stack = set(), [rev]
        while stack:
            r = stack.pop()
            if r not in out:
                out.add(r)
                stack.extend(self.revs[r].down)
        return out

    def resolve(self, spec: str | None, current: str | None = None) -> str | None:
        """Turn 'head', 'base', a full/partial id, or '+N'/'-N' into a revision id."""
        if spec in (None, "base"):
            return None
        if spec in self.revs:  # also when it is the start of another id
            return spec
        if spec == "head":
            heads = self.heads
            if not heads:
                where = f" in {self.source}" if self.source else ""
                raise RevisionError(
                    f"No revisions found{where}. To use an installed revision package, "
                    "put package = \"<name>\" in rectifits.toml instead of versions."
                )
            if len(heads) != 1:
                raise RevisionError(f"Multiple heads {heads}; name one, or add a merge revision")
            return heads[0]
        if spec[0] in "+-" and spec[1:].isdigit():
            return self._relative(current, int(spec))
        matches = [rid for rid in self.revs if rid.startswith(spec)]
        if len(matches) == 1:
            return matches[0]
        raise RevisionError(f"{'Ambiguous' if matches else 'Unknown'} revision {spec!r}")

    def _relative(self, current: str | None, steps: int) -> str | None:
        rev = current
        for _ in range(abs(steps)):
            if steps > 0:
                kids = [r.id for r in self.revs.values() if r.down == ((rev,) if rev else ())]
                if len(kids) != 1:
                    raise RevisionError(f"Cannot step forward from {rev or 'base'}: {len(kids)} children")
                rev = kids[0]
            else:
                if rev is None:
                    raise RevisionError("Already at base")
                down = self.revs[rev].down
                if len(down) > 1:
                    raise RevisionError(f"Cannot step back past merge {rev}")
                rev = down[0] if down else None
        return rev

    # -- plans -------------------------------------------------------------
    def upgrade_path(self, current: str | None, target: str | None) -> list[Revision]:
        have = self.ancestors(current)
        want = self.ancestors(target)
        if not have <= want:
            raise RevisionError(f"{target} is not a descendant of {current}; use downgrade")
        return [self.revs[r] for r in self._order if r in want - have]

    def downgrade_path(self, current: str | None, target: str | None) -> list[Revision]:
        have = self.ancestors(current)
        want = self.ancestors(target)
        if not want <= have:
            raise RevisionError(f"{target} is not an ancestor of {current}; use upgrade")
        return [self.revs[r] for r in reversed(self._order) if r in have - want]
