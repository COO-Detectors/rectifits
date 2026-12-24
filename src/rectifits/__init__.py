"""rectifits: versioned, reversible migrations for FITS (and HDF5) header metadata.

Command line: ``rectifits upgrade`` rewrites files on disk.
Library: ``rectifits.load(...)`` returns a :class:`Rectifier` that fixes headers of an
open HDUList in memory. See :mod:`rectifits.library`.
"""

from importlib.metadata import PackageNotFoundError, version

from rectifits.library import Rectifier, Result, UnsafeModeError, load
from rectifits.ops import Operations

__all__ = ["Operations", "Rectifier", "Result", "UnsafeModeError", "load"]

try:  # set from git tags at install time (hatch-vcs / setuptools_scm)
    __version__ = version("rectifits")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "0+unknown"
