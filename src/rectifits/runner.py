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
    copy: Path | None = None  # with copy_to: the copy that was migrated (the original is untouched)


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
    copy_to: Path | None = None,
) -> list[FileResult]:
    """Move every file to ``target``. Each file is migrated in one transaction:
    all of its revisions apply, or the file is left untouched.

    With ``copy_to``, each file is first copied into that directory (same name) and only
    the copy is migrated; the original and its sidecar entry are left alone. The copy
    starts from the original's revision and gets its own stamp. A copy whose migration
    fails is removed again. Existing files in ``copy_to`` are never overwritten.
    """
    if copy_to is not None and backup:
        raise ValueError("--backup and --copy-to don't combine: the original is never changed")
    if copy_to is not None and not dry_run:
        copy_to.mkdir(parents=True, exist_ok=True)
    store = StampStore(config)
    results: list[FileResult] = []
    for path in files:
        try:
            if copy_to is not None and not dry_run:
                results.append(_migrate_copy(config, rf, store, path, copy_to, target, direction))
            else:
                results.append(_migrate_one(config, rf, store, path, target, direction, dry_run, backup))
        except Exception as e:  # keep going; report per file
            results.append(FileResult(path, None, None, error=f"{type(e).__name__}: {e}"))
    if not dry_run:
        store.save()
    return results


def _migrate_copy(config, rf, store, path, copy_to, target, direction) -> FileResult:
    dest = copy_to / path.name
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; not overwriting it")
    stamp_key = config.stamp_key or rf.stamp_key
    # The original's revision: its sidecar entry is keyed by the original's path.
    with adapter_for(path, writable=False, stamp_key=stamp_key) as adapter:
        start = current_revision(rf, store, path, adapter)
        recorded = store.read(path, adapter)  # None if ``start`` came from detect_start
    shutil.copyfile(path, dest)  # follows symlinks (git-annex); doesn't copy read-only modes
    try:
        result = _migrate_one(config, rf, store, dest, target, direction, False, False,
                              start=start, context_path=path)
    except BaseException:
        dest.unlink(missing_ok=True)
        if config.uses_sidecar:
            store.sidecar.set(dest, None)  # the copy is gone, so is its entry
        raise
    if not result.applied and config.uses_sidecar:
        # Already at the target: the copy is stamped (or not) as the original is.
        store.sidecar.set(dest, recorded)
        store.save()
    result.path, result.copy = path, dest
    return result


_UNSET = object()


def _migrate_one(config, rf, store, path, target, direction, dry_run, backup,
                 start=_UNSET, context_path=None) -> FileResult:
    stamp_key = config.stamp_key or rf.stamp_key
    with adapter_for(path, writable=not dry_run, stamp_key=stamp_key) as adapter:
        current = current_revision(rf, store, path, adapter) if start is _UNSET else start
        ctx_path = context_path or path
        context = rf.load_context(ctx_path) if rf.load_context else None
        # The stamp store decides where the stamp goes (file, sidecar, both).
        r = core.apply(adapter, rf.graph, current, target, direction, context=context,
                       write_stamp=False, legacy=rf.legacy_keys)
        result = FileResult(path, r.start, r.end, r.applied, r.changes)
        if r.applied and not dry_run:
            if backup:
                shutil.copy2(path, _backup_path(path))
            store.write(path, adapter, r.end)  # commits, then updates the sidecar
        return result


def _backup_path(path: Path) -> Path:
    """``a.fits.bak``, or ``a.fits.1.bak``, ``a.fits.2.bak``, ... if that is taken: an
    earlier backup (the first is the original file) is never overwritten."""
    candidate, n = path.with_name(f"{path.name}.bak"), 0
    while candidate.exists() or candidate.is_symlink():
        n += 1
        candidate = path.with_name(f"{path.name}.{n}.bak")
    return candidate


def stamp(config: Config, rf: Rectifier, files: list[Path], target: str) -> list[FileResult]:
    """Set the stamp without running any migrations."""
    store = StampStore(config)
    dest = rf.graph.resolve(target)
    stamp_key = config.stamp_key or rf.stamp_key
    results = []
    for path in files:
        try:
            # With the stamp only in the sidecar, the file itself (perhaps read-only) isn't written.
            sidecar = None if config.uses_file_stamp else store.sidecar
            with adapter_for(path, writable=sidecar is None, stamp_key=stamp_key) as adapter:
                before = adapter.read_stamp() if sidecar is None else sidecar.get(path)
                if sidecar is None:
                    store.write(path, adapter, dest)
                else:
                    sidecar.set(path, dest)
            results.append(FileResult(path, before, dest))
        except Exception as e:
            results.append(FileResult(path, None, None, error=f"{type(e).__name__}: {e}"))
    store.save()
    return results
