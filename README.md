# rectifits

Versioned, reversible migrations for the header metadata of FITS files (and HDF5
attributes), in the spirit of [Alembic](https://alembic.sqlalchemy.org/).

When a pipeline writes bad or outdated headers, write a *revision* that fixes them,
then bring every file to the latest revision. Each file records which revision it
is at, so the same command works on a mix of old and new files, and can be undone.

> Status: early development. FITS is the primary target; HDF5 support is minimal.

## Quick start

```bash
pip install -e '.[dev]'
rectifits init --stamp both          # writes rectifits.toml and migrations/versions/
rectifits revision -m "fix DATE-OBS format"            # Python revision
rectifits revision -m "rename EXPTIM" --yaml           # declarative revision
rectifits upgrade --dry-run          # show what would change in every file
rectifits upgrade                    # apply
rectifits current                    # how many files are at each revision
rectifits downgrade -1               # undo the latest revision
```

## Revisions

Python:

```python
from rectifits import helpers

revision = "3f9a1c2b7d10"
down_revision = None
message = "fix DATE-OBS format"

def upgrade(op):
    helpers.normalize_date(op, "DATE-OBS")
    op.set_if_missing("TIMESYS", "UTC", "time scale of DATE-OBS")
    op.rename("EXPTIM", "EXPTIME", unit="SCI")

def downgrade(op):
    op.rename("EXPTIME", "EXPTIM", unit="SCI")
    op.delete("TIMESYS")
```

YAML (rename/move-only revisions need no `downgrade`, it is generated):

```yaml
revision: 8c1d0e4f2a93
down_revision: 3f9a1c2b7d10
message: rename EXPTIM
upgrade:
  - rename: {from: EXPTIM, to: EXPTIME, unit: SCI}
  - helper: {name: to_number, key: AIRMASS}
```

### `op` API

| Call | Effect |
|---|---|
| `op.get(key, default, unit=)` / `op.has(key, unit=)` / `op.keys(unit=)` | read |
| `op.set(key, value, comment=, unit=)` | create or update (keeps existing comment) |
| `op.set_if_missing(key, value, comment=, unit=)` | add only when absent |
| `op.delete(key, unit=)` | remove |
| `op.rename(old, new, unit=)` | rename, keeping value and comment |
| `op.move(key, src, dst)` | move between HDUs / groups |
| `op.transform(key, fn, unit=)` | replace value with `fn(value)` |
| `op.history(text)` | add a FITS HISTORY card |
| `op.adapter.header(unit)` | raw astropy `Header`, for anything else |

`unit` is an HDU index or EXTNAME for FITS, an object path for HDF5. Structural
keywords (`NAXISn`, `BITPIX`, `TFORMn`, ...) are protected.

### Helpers

`normalize_date`, `to_number`, `strip_strings`, `rename_many`, `normalize_unit`,
`fits_verify_fix`. See `src/rectifits/helpers.py`.

## Where revisions are recorded

Set `stamp` in `rectifits.toml`:

- `file`: a keyword in the primary header (`RECTREV`) or a root attribute (HDF5)
- `sidecar`: a JSON manifest next to `rectifits.toml`, for read-only archives
- `both`: both, and `rectifits current` / `upgrade` refuse to run if they disagree

## Safety

- `--dry-run` prints a per-file diff and writes nothing.
- FITS files are rewritten to a temporary file and renamed into place, so a failed
  migration never leaves a half-written file. `--backup` keeps a `.bak` copy.
- `CHECKSUM`/`DATASUM` are refreshed on edited HDUs that had them.
- Each file migrates as one unit: if any revision fails, the file is left untouched
  and the run continues with the next file.

## Development

```bash
uv venv && uv pip install -e '.[dev]'
pytest
```
