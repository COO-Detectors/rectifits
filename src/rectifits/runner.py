"""Apply upgrade/downgrade plans to files."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from rectifits.adapters import adapter_for
from rectifits.config import Config
from rectifits.ops import Change, Operations
from rectifits.revision import Revision, RevisionError, RevisionGraph
from rectifits.stamp import StampStore


@dataclass
class FileResult:
    path: Path
    start: str | None
    end: str | None
    applied: list[str] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)
    error: str | None = None


def migrate(
    config: Config,
    graph: RevisionGraph,
    files: list[Path],
    target: str,
    direction: str,
    dry_run: bool = False,
    backup: bool = False,
) -> list[FileResult]:
    """Move every file to ``target``. Each file is migrated in one transaction:
    all of its revisions apply, or the file is left untouched."""
    store = StampStore(config)
    results: list[FileResult] = []
    for path in files:
        try:
            results.append(_migrate_one(config, graph, store, path, target, direction, dry_run, backup))
        except Exception as e:  # keep going; report per file
            results.append(FileResult(path, None, None, error=f"{type(e).__name__}: {e}"))
    if not dry_run:
        store.save()
    return results


def _migrate_one(config, graph, store, path, target, direction, dry_run, backup) -> FileResult:
    with adapter_for(path, writable=not dry_run, stamp_key=config.stamp_key) as adapter:
        current = store.read(path, adapter)
        if current is not None and current not in graph.revs:
            raise RevisionError(f"stamped with unknown revision {current}")
        dest = graph.resolve(target, current)
        if direction == "up":
            plan = graph.upgrade_path(current, dest)
        else:
            plan = graph.downgrade_path(current, dest)

        result = FileResult(path, current, dest)
        if not plan:
            return result

        op = Operations(adapter)
        for rev in plan:
            _run(rev, op, direction)
            result.applied.append(rev.id)
        result.changes = op.changes

        if not dry_run:
            if backup:
                shutil.copy2(path, path.with_name(path.name + ".bak"))
            store.write(path, adapter, dest)
            adapter.commit()
        return result


def _run(rev: Revision, op: Operations, direction: str) -> None:
    if direction == "up":
        rev.upgrade(op)
        return
    if rev.downgrade is None:
        raise RevisionError(f"revision {rev.id} ({rev.path.name}) has no downgrade")
    rev.downgrade(op)


def stamp(config: Config, graph: RevisionGraph, files: list[Path], target: str) -> list[FileResult]:
    """Set the stamp without running any migrations."""
    store = StampStore(config)
    dest = graph.resolve(target)
    results = []
    for path in files:
        try:
            with adapter_for(path, writable=True, stamp_key=config.stamp_key) as adapter:
                before = adapter.read_stamp() if config.uses_file_stamp else store.sidecar.get(path)
                store.write(path, adapter, dest)
                adapter.commit()
            results.append(FileResult(path, before, dest))
        except Exception as e:
            results.append(FileResult(path, None, None, error=f"{type(e).__name__}: {e}"))
    store.save()
    return results
