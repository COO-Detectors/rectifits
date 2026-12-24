"""rectifits: versioned, reversible migrations for FITS (and HDF5) header metadata.

Command line: ``rectifits upgrade`` rewrites files on disk.
Library: ``rectifits.load(...)`` returns a :class:`Rectifier` that fixes headers of an
open HDUList in memory. See :mod:`rectifits.library`.
"""

from rectifits.library import Rectifier, Result, UnsafeModeError, load
from rectifits.ops import Operations

__all__ = ["Operations", "Rectifier", "Result", "UnsafeModeError", "load"]
__version__ = "0.1.0.dev0"
