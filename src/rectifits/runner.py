"""File mode: apply revisions to files on disk (used by the CLI)."""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

from rectifits import core
from rectifits.adapters import adapter_for
from rectifits.config import Config
from rectifits.library import Rectifier
from rectifits.ops import Change
from rectifits.stamp import StampStore


@dataclass
class FileResult:
    path: Path
    start: str | None
    end: str | None
    applied: list[str] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)
    error: str | None = None


def current_revision(rf: Rectifier, store: StampStore, path: Path, adapter) -> str | None:
    """Stamp (file and/or sidecar), else the package's ``detect_start``, else base."""
    rev = store.read(path, adapter)
    if rev is None and rf.detect_start is not None:
        rev = rf.detect_start(adapter)
    return rev


def migrate(
    config: Config,
    rf: Rectifier,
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
            results.append(_migrate_one(config, rf, store, path, target, direction, dry_run, backup))
        except Exception as e:  # keep going; report per file
            results.append(FileResult(path, None, None, error=f"{type(e).__name__}: {e}"))
    if not dry_run:
        store.save()
    return results


def _migrate_one(config, rf, store, path, target, direction, dry_run, backup) -> FileResult:
    stamp_key = config.stamp_key or rf.stamp_key
    with adapter_for(path, writable=not dry_run, stamp_key=stamp_key) as adapter:
        current = current_revision(rf, store, path, adapter)
        context = rf.load_context(path) if rf.load_context else None
        # The stamp store decides where the stamp goes (file, sidecar, both).
        r = core.apply(adapter, rf.graph, current, target, direction, context=context,
                       write_stamp=False, legacy=rf.legacy_keys)
        result = FileResult(path, r.start, r.end, r.applied, r.changes)
        if r.applied and not dry_run:
            if backup:
                shutil.copy2(path, path.with_name(path.name + ".bak"))
            store.write(path, adapter, r.end)
            adapter.commit()
        return result


def stamp(config: Config, rf: Rectifier, files: list[Path], target: str) -> list[FileResult]:
    """Set the stamp without running any migrations."""
    store = StampStore(config)
    dest = rf.graph.resolve(target)
    stamp_key = config.stamp_key or rf.stamp_key
    results = []
    for path in files:
        try:
            with adapter_for(path, writable=True, stamp_key=stamp_key) as adapter:
                before = adapter.read_stamp() if config.uses_file_stamp else store.sidecar.get(path)
                store.write(path, adapter, dest)
                adapter.commit()
            results.append(FileResult(path, before, dest))
        except Exception as e:
            results.append(FileResult(path, None, None, error=f"{type(e).__name__}: {e}"))
    store.save()
    return results
