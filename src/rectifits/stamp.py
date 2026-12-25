"""Where each file's current revision is recorded: in the file, in a sidecar, or both."""

from __future__ import annotations

import json
import os
from pathlib import Path

from rectifits.adapters.base import HeaderAdapter
from rectifits.config import Config, canonical


class StampMismatch(Exception):
    pass


class Sidecar:
    """JSON manifest mapping file paths (relative to the project root) to revisions."""

    def __init__(self, path: Path, root: Path):
        self.path = path
        self.root = root
        self.data: dict[str, str] = json.loads(path.read_text()) if path.exists() else {}

    def _key(self, file: Path) -> str:
        try:
            return str(canonical(file).relative_to(self.root))
        except ValueError:
            return str(canonical(file))

    def get(self, file: Path) -> str | None:
        return self.data.get(self._key(file))

    def set(self, file: Path, revision: str | None) -> None:
        k = self._key(file)
        if revision is None:
            self.data.pop(k, None)
        else:
            self.data[k] = revision

    def save(self) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(dict(sorted(self.data.items())), indent=2) + "\n")
        os.replace(tmp, self.path)


class StampStore:
    def __init__(self, config: Config):
        self.config = config
        self.sidecar: Sidecar | None = None
        if config.uses_sidecar:
            if config.sidecar is None:
                raise ValueError(f"stamp = {config.stamp!r} needs a sidecar path")
            self.sidecar = Sidecar(config.sidecar, config.root)

    def read(self, file: Path, adapter: HeaderAdapter) -> str | None:
        in_file = adapter.read_stamp() if self.config.uses_file_stamp else None
        in_side = self.sidecar.get(file) if self.sidecar else None
        if self.config.stamp == "both" and in_file != in_side:
            raise StampMismatch(
                f"file stamp {in_file or 'base'} != sidecar {in_side or 'base'}; "
                "fix with 'rectifits stamp'"
            )
        return in_file if self.config.uses_file_stamp else in_side

    def write(self, file: Path, adapter: HeaderAdapter, revision: str | None) -> None:
        """Record ``revision`` and commit the file: the in-file stamp goes into the
        adapter, which is committed, and only then is the sidecar updated and saved. So a
        failed write never leaves the sidecar ahead of the file, and a run that is
        interrupted later has already recorded every file it finished."""
        if self.config.uses_file_stamp:
            adapter.write_stamp(revision)
        adapter.commit()
        if self.sidecar:
            self.sidecar.set(file, revision)
            self.sidecar.save()

    def save(self) -> None:
        if self.sidecar:
            self.sidecar.save()
