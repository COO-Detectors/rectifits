# rectifits

Versioned, reversible migrations for the header metadata of FITS files (and HDF5
attributes), in the spirit of [Alembic](https://alembic.sqlalchemy.org/).

When a pipeline writes bad or outdated headers, write a *revision* that fixes them,
then bring every file to the latest revision. Each file records which revision it
is at, so the same command works on a mix of old and new files, and can be undone.

> Status: early development. FITS is the primary target; HDF5 attributes are supported
> in both the CLI and the library (`pip install rectifits[hdf5]`).

## Quick start

```bash
pip install -e '.[dev]'
rectifits init --stamp both          # writes rectifits.toml and migrations/versions/
rectifits revision -m "fix DATE-OBS format"            # Python revision
rectifits revision -m "rename EXPTIM" --yaml           # declarative revision
rectifits upgrade --dry-run          # show what would change in every file
rectifits upgrade                    # apply, in place
rectifits upgrade --copy-to fixed/   # apply to copies in fixed/, leaving the originals alone
rectifits current                    # how many files are at each revision
rectifits downgrade -1               # undo the latest revision
```

## Two ways to use it

**Command line** (`rectifits upgrade`) rewrites files on disk, as above.

**Python library** fixes the headers of FITS data you already have open, in memory,
without touching the file:

```python
import rectifits
from astropy.io import fits

rf = rectifits.load("dtu")            # installed revision package, module, rectifits.toml or versions dir

with fits.open(path) as hdul:         # read-only
    result = rf.upgrade(hdul)         # in place; result.changes lists every edit
    hdul[0].header["MJD-OBS"]

with rf.open(path) as hdul:           # open read-only and upgrade in one step
    print(hdul.rectifits.applied)

fixed = rf.upgrade(hdul, copy=True).hdul   # leave the open HDUList alone
```

- Edits are in place by default. `copy=True` works on copied headers (compressed images are
  decompressed into the copy).
- An HDUList opened with `mode="update"` is refused unless you pass `copy=True` or
  `allow_update=True`, because astropy would write the fixes back to the file on close.
- If a revision fails, every edit already made is undone before the error is raised.
- `CHECKSUM`/`DATASUM` are left stale. `hdul.writeto(out, checksum=True)` recomputes them.
- The fixed headers carry the revision stamp (`RECTREV`), so later code can tell they were corrected.

## Revision packages

Instrument-specific revisions live in their own installable package, registered under an
entry point, so the library and the CLI can both find them:

```toml
# the revision package's pyproject.toml
[project.entry-points."rectifits.revisions"]
dtu = "dtu_rectifits"
```

```toml
# a data project's rectifits.toml
[rectifits]
package = "dtu"
files = ["**/*.fits"]
```

`package` is always an installed package or importable module, never a folder that happens to
have the same name.

The package can define `VERSIONS` (default `<package>/versions`), `STAMP_KEY`,
`detect_start(adapter)` (the revision of an unstamped file, e.g. from which writer version
made it), and `load_context(path)` (data revisions read as `op.context`, e.g. the run's
`metadata.yml`). See `src/rectifits/library.py`.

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

YAML (rename/move-only revisions need no `downgrade`, it is generated, unless they use
`overwrite: true`, which can't be undone):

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
| `op.rename(old, new, unit=, nth=, duplicate_ok=)` | rename, keeping value, comment and position; `nth` picks one of duplicate cards (-1 = last); case-only renames allowed |
| `op.drop_duplicates(key, unit=, nth=)` | remove later cards repeating `key` with the same value (FITS); returns how many. `nth`: compare with, and keep, that occurrence instead of the first |
| `op.duplicate(key, before=, unit=, comment=, nth=)` | insert a copy of `key`'s card before `before` (comment: that card's, or `comment`): the downgrade of `drop_duplicates` |
| `op.comment_is(key, text, unit=)` | whether a card's comment is `text`, allowing for FITS cutting long comments; use in downgrades to recognise cards a revision wrote |
| `op.get_comment(key, unit=)` / `op.set_comment(key, text, unit=)` | read or set a card's comment (on a deprecated card, sets the stored original after the marker) |
| `op.get_all(key, unit=)` | values of every card with that name (FITS duplicates) |
| `op.move(key, src, dst)` | move between HDUs / groups |
| `op.transform(key, fn, unit=)` | replace value with `fn(value)` |
| `op.history(text)` | add a FITS HISTORY card |
| `op.commentary(kind=)` / `op.add_commentary(text, kind=)` / `op.delete_commentary(match, kind=)` | read, add or remove COMMENT/HISTORY cards (exact text, regex or predicate) |
| `op.adapter.header(unit)` | raw astropy `Header`, for anything else (these edits don't show in dry runs and can't be undone if a later step fails) |
| `op.deprecate(key, replacement=, reason=)` | mark a card `DEPRECATED[<rev>]: use <replacement> \| <old comment>` without removing it |
| `op.undeprecate(key, unit=)` | remove the marker and restore the old comment (for downgrades) |
| `op.deprecated(unit=)` | every marked card (key, revision, replacement, value) |
| `op.drop_deprecated(revisions=)` | remove marked cards, archiving each verbatim in `RFDROP` HISTORY lines |
| `op.restore_dropped()` | put back what this revision dropped, at the old positions (for its downgrade) |
| `op.get_raw(key)` | a legacy key's original value, ignoring its `FIX` copy |

`unit` is an HDU index or EXTNAME for FITS, an object path for HDF5. Structural
keywords (`NAXISn`, `BITPIX`, `TFORMn`, ...) are protected.

### Legacy keys and deprecation

Some keys are read by code you can't change yet. A revision package lists them in
`LEGACY_KEYS`, and the ops then never remove or change those cards:

- `op.rename(K, NEW)` keeps `K` and adds `NEW` right after it
- `op.set(K, v)` with a different value keeps `K` and writes `v` to `HIERARCH FIX K`
  right after it; `op.get(K)` returns the fixed value, `op.get_raw(K)` the original
- `op.rename(OTHER, K, overwrite=True)` keeps `K` and writes `OTHER`'s value to `FIX K`
- `op.delete(K)` only marks `K` deprecated; case-only renames are skipped

Each kept card's comment becomes `DEPRECATED[<revision>]: use <replacement> | <old
comment>` (cut at the 80-character card limit; rectifits recognises a cut-off marker). Downgrades undo it with the inverse op
(`op.set(K, original)`, `op.rename(NEW, K)`), which removes the copy and restores the old
comment. Once downstream code has moved on, a later revision removes the cards:

```python
def upgrade(op):
    op.drop_deprecated(["dtu0005"])   # or no argument: every marked card
def downgrade(op):
    op.restore_dropped()              # brings back exactly what upgrade dropped
```

### Helpers

`normalize_date`, `to_number`, `to_bool`, `strip_strings`, `rename_many`, `normalize_unit`,
`fits_verify_fix`. See `src/rectifits/helpers.py`.

## HDF5

The same revisions and `op` calls work on HDF5 files: `unit` is an object path (`"/"`,
`"/frames"`), keys are attribute names, and names may contain `/` (`"Camera/gain"`).

- Values come back as plain Python (`int`, `float`, `bool`, `str`; string arrays as
  lists, other arrays as numpy). Overwriting an attribute with a value of the same kind
  keeps its stored type (fixed-length string, `int16`, ...), or gets a wider one if the
  value doesn't fit. Attributes that are renamed, or dropped and restored, keep their
  exact type and bytes, so a downgrade gives back the original file's attributes.
- Bytes that aren't valid UTF-8 are read as surrogate escapes (Latin-1 `°C` is
  `"\udcb0C"`) and written back unchanged.
- Attributes have no comments, so comments (deprecation markers included) are kept in
  one JSON attribute per object, `rectifits_comments`, and archived HISTORY/COMMENT
  texts (from `drop_deprecated`) in `rectifits_commentary`. Both exist only while they
  hold something and are hidden from `op.keys`.
- Files on disk are changed by copy-edit-rename: the file is copied next to itself,
  the copy's attributes edited and fsynced, then renamed over the original. A failed
  write leaves the original alone. Symlinks (locked git-annex files) are refused.
- Library mode: h5py can't edit a read-only file, so the fixes go into an in-memory
  copy (memory use is the file's size). `rf.open("run.h5")` returns it;
  `rf.upgrade(f).file` gives it for a file you opened yourself. A file opened `"r+"`
  is only edited (on disk) with `allow_update=True`.

## Where revisions are recorded

Set `stamp` in `rectifits.toml`:

- `file`: a keyword in the primary header (`RECTREV`) or a root attribute (HDF5)
- `sidecar`: a JSON manifest next to `rectifits.toml`, for read-only archives
- `both`: both, and `rectifits current` / `upgrade` refuse to run if they disagree

## Safety

- `--dry-run` prints a per-file diff and writes nothing.
- FITS files are rewritten to a temporary file and renamed into place, so a failed
  migration never leaves a half-written file. `--backup` keeps a `.bak` copy; later
  backups are numbered (`a.fits.1.bak`), so `a.fits.bak` stays the original.
- The sidecar is saved after every file, so an interrupted run can simply be repeated.
- `--copy-to DIR` (upgrade and downgrade) copies each file into `DIR` under the same
  name and migrates only the copy. The copy starts from the original's revision and gets
  its own stamp (and sidecar entry); the original and its entry are not touched. Symlinks
  such as locked git-annex files are followed, so the copy is a plain writable file.
  Existing files in `DIR` are never overwritten, and a copy whose migration fails is
  removed. Without `--copy-to`, files are migrated in place.
- `CHECKSUM`/`DATASUM` are refreshed on edited HDUs that had them.
- Rewritten files keep their permissions, and `.fits.gz` files stay compressed. Symlinks and
  read-only files are refused; make them writable first, or use `--copy-to`.
- `rectifits stamp` with `stamp = "sidecar"` only updates the manifest, never the files.
- Each file migrates as one unit: if any revision fails, the file is left untouched
  and the run continues with the next file.

## Versions

The package version comes from git tags (hatch-vcs, which runs setuptools_scm): tag a
release `vX.Y.Z` and that commit builds as `X.Y.Z`; later commits are
`X.Y.(Z+1).devN+g<hash>`, and before the first tag `0.1.devN+g<hash>`. An editable
install computes it when installed, so reinstall (`uv sync`, or any `uv run`) to see a
new commit or tag. Push tags with `git push --tags`.

## Development

```bash
uv venv && uv pip install -e '.[dev]'
pytest                # add --cov for coverage
ruff check            # lint; --fix corrects what it can
mypy                  # type check
```

CI runs all of these. It fails if coverage (lines and branches) drops below the `fail_under`
in `pyproject.toml`; the full table is in the summary of each run.
