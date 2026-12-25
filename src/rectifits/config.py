"""Project configuration, read from ``rectifits.toml``.

Example::

    [rectifits]
    versions = "migrations/versions"   # revision scripts...
    # package = "dtu"                  # ...or an installed revision package instead
    files = ["data/**/*.fits"]         # globs, relative to this file
    stamp = "both"                     # "file" | "sidecar" | "both"
    stamp_key = "RECTREV"              # FITS keyword / HDF5 attribute
    sidecar = "rectifits-manifest.json"
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

CONFIG_NAME = "rectifits.toml"


def canonical(p: Path) -> Path:
    """Absolute path with its directories resolved but the final component kept.

    Files may be symlinks (git-annex): resolving them would replace the file's name
    with the annex object's, and writes would go behind git-annex's back.
    """
    p = Path(p).absolute()
    return p.parent.resolve() / p.name


STAMP_MODES = ("file", "sidecar", "both")


@dataclass
class Config:
    root: Path
    versions: Path
    files: list[str] = field(default_factory=list)
    stamp: str = "file"
    stamp_key: str | None = None
    sidecar: Path | None = None
    package: str | None = None
    path: Path | None = None

    @property
    def uses_file_stamp(self) -> bool:
        return self.stamp in ("file", "both")

    @property
    def uses_sidecar(self) -> bool:
        return self.stamp in ("sidecar", "both")

    def resolve_files(self, explicit: list[str] | None = None) -> list[Path]:
        """Files named on the command line, else the configured globs."""
        if explicit:
            return [canonical(Path(p)) for p in explicit]
        out: list[Path] = []
        for pattern in self.files:
            out.extend(sorted(self.root.glob(pattern)))
        return [canonical(p) for p in dict.fromkeys(out) if p.is_file()]


def find_config(start: Path | None = None) -> Path:
    here = (start or Path.cwd()).resolve()
    for d in (here, *here.parents):
        if (d / CONFIG_NAME).is_file():
            return d / CONFIG_NAME
    raise FileNotFoundError(f"No {CONFIG_NAME} found here or in any parent; run 'rectifits init'")


def load_config(path: Path | None = None) -> Config:
    path = Path(path) if path else find_config()
    data = tomllib.loads(path.read_text()).get("rectifits", {})
    root = path.parent.resolve()
    stamp = data.get("stamp", "file")
    if stamp not in STAMP_MODES:
        raise ValueError(f"stamp must be one of {STAMP_MODES}, got {stamp!r}")
    sidecar = data.get("sidecar", "rectifits-manifest.json")
    return Config(
        root=root,
        versions=root / data.get("versions", "migrations/versions"),
        files=list(data.get("files", [])),
        stamp=stamp,
        stamp_key=data.get("stamp_key"),
        sidecar=root / sidecar,
        package=data.get("package"),
        path=path.resolve(),
    )
