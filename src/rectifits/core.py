"""Apply a revision plan to one open adapter. Shared by the CLI and the library.

Nothing here touches the disk: the caller decides whether to commit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rectifits.adapters.base import HeaderAdapter
from rectifits.ops import Change, Operations
from rectifits.revision import Revision, RevisionError, RevisionGraph


@dataclass
class ApplyResult:
    start: str | None
    end: str | None
    applied: list[str] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.applied)


def plan(
    graph: RevisionGraph, current: str | None, target: str | None, direction: str
) -> tuple[str | None, list[Revision]]:
    if current is not None and current not in graph.revs:
        raise RevisionError(f"stamped with unknown revision {current}")
    dest = graph.resolve(target, current)
    if direction == "up":
        return dest, graph.upgrade_path(current, dest)
    if direction == "down":
        return dest, graph.downgrade_path(current, dest)
    raise ValueError(f"direction must be 'up' or 'down', got {direction!r}")


def apply(
    adapter: HeaderAdapter,
    graph: RevisionGraph,
    current: str | None,
    target: str | None,
    direction: str = "up",
    context: Any = None,
    write_stamp: bool = True,
    legacy: Any = (),
) -> ApplyResult:
    """Run every revision between ``current`` and ``target`` against ``adapter``.

    All-or-nothing: if a revision raises, every edit made so far is undone in
    memory before the exception propagates, so the adapter is left as it was.
    """
    dest, revs = plan(graph, current, target, direction)
    result = ApplyResult(current, dest)
    if not revs:
        return result

    op = Operations(adapter, context=context, legacy=frozenset(legacy))
    old_stamp = adapter.read_stamp()
    try:
        for rev in revs:
            op.revision = rev.id
            if direction == "up":
                rev.upgrade(op)
            else:
                if rev.downgrade is None:
                    raise RevisionError(f"revision {rev.id} ({rev.path.name}) has no downgrade")
                rev.downgrade(op)
            result.applied.append(rev.id)
        if write_stamp:
            adapter.write_stamp(dest)
    except BaseException:
        op.revert(list(op.changes))
        if write_stamp:
            adapter.write_stamp(old_stamp)
        raise
    result.changes = op.changes
    return result
