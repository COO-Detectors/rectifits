"""Command-line interface: ``rectifits <command>``."""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from rectifits import runner
from rectifits.adapters import adapter_for
from rectifits.config import CONFIG_NAME, Config, load_config
from rectifits.library import Rectifier, from_config
from rectifits.revision import RevisionError
from rectifits.stamp import StampStore

CONFIG_TEMPLATE = """\
[rectifits]
# Where revision scripts live.
versions = "migrations/versions"
# Files to migrate (globs, relative to this file). Can be overridden per command.
files = ["data/**/*.fits"]
# Where each file's revision is recorded: "file", "sidecar" or "both".
stamp = "{stamp}"
# FITS keyword / HDF5 attribute for the in-file stamp.
stamp_key = "RECTREV"
# Manifest used when stamp is "sidecar" or "both".
sidecar = "rectifits-manifest.json"
"""

PY_TEMPLATE = '''\
"""{doc}

Revision ID: {rev}
Revises: {down_str}
Created: {created}
"""

from rectifits import helpers  # noqa: F401

revision = "{rev}"
down_revision = {down!r}
message = {message!r}


def upgrade(op):
    pass


def downgrade(op):
    pass
'''

YAML_TEMPLATE = """\
revision: {rev}
down_revision: {down_yaml}
message: {message}
# created: {created}

upgrade:
  # - rename: {{from: OLDKEY, to: NEWKEY}}
  # - set: {{key: TIMESYS, value: UTC, comment: "time scale", if_missing: true}}
  # - helper: {{name: normalize_date, key: DATE-OBS}}
  []

# Omit 'downgrade' to have rename/move-only revisions inverted automatically.
# downgrade: []
"""


def _rf(cfg: Config) -> Rectifier:
    if not cfg.package and not cfg.versions.is_dir():
        raise SystemExit(f"Versions directory {cfg.versions} not found; run 'rectifits init'")
    assert cfg.path is not None  # load_config sets it
    return from_config(cfg.path)


def _versions(rf: Rectifier) -> Path:
    assert rf.versions is not None  # from_config sets it
    return rf.versions


def _short(rev: str | None) -> str:
    return rev[:12] if rev else "base"


# -- commands ------------------------------------------------------------------
def cmd_init(args) -> int:
    root = Path(args.directory).resolve()
    cfg_path = root / CONFIG_NAME
    if cfg_path.exists():
        print(f"{cfg_path} already exists", file=sys.stderr)
        return 1
    (root / "migrations" / "versions").mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(CONFIG_TEMPLATE.format(stamp=args.stamp))
    print(f"Created {cfg_path} and migrations/versions/")
    return 0


def _python_script(rev: str, down, down_str: str, message: str, created: str) -> str:
    doc = message.replace("\\", "\\\\").replace('"""', "'''")
    if doc.endswith('"'):
        doc += " "
    return PY_TEMPLATE.format(rev=rev, down=down, down_str=down_str, doc=doc, message=message, created=created)


def cmd_revision(args) -> int:
    cfg = load_config(args.config)
    rf = _rf(cfg)
    graph, versions = rf.graph, _versions(rf)
    rev = uuid.uuid4().hex[:12]
    if args.head:
        down = graph.resolve(args.head)
    else:
        heads = graph.heads
        if len(heads) > 1:
            print(f"Multiple heads {heads}; pass --head, or use 'rectifits merge'", file=sys.stderr)
            return 1
        down = heads[0] if heads else None
    slug = re.sub(r"[^a-z0-9]+", "_", args.message.lower()).strip("_")[:40] or "revision"
    created = datetime.now(UTC).isoformat(timespec="seconds")
    if args.yaml:
        path = versions / f"{rev}_{slug}.yaml"
        path.write_text(YAML_TEMPLATE.format(rev=rev, down_yaml=json.dumps(down),
                                             message=json.dumps(args.message), created=created))
    else:
        path = versions / f"{rev}_{slug}.py"
        path.write_text(_python_script(rev, down, down or "<base>", args.message, created))
    print(f"Created {path}")
    return 0


def cmd_merge(args) -> int:
    cfg = load_config(args.config)
    rf = _rf(cfg)
    graph = rf.graph
    resolved = [graph.resolve(r) for r in (args.revisions or graph.heads)]
    parents = tuple(p for p in resolved if p is not None)
    if len(parents) != len(resolved):
        print("Cannot merge 'base': it is not a revision", file=sys.stderr)
        return 1
    if len(parents) < 2:
        print("Need at least two revisions to merge", file=sys.stderr)
        return 1
    rev = uuid.uuid4().hex[:12]
    created = datetime.now(UTC).isoformat(timespec="seconds")
    msg = args.message or "merge " + ", ".join(p[:8] for p in parents)
    path = _versions(rf) / f"{rev}_merge.py"
    path.write_text(_python_script(rev, parents, ", ".join(parents), msg, created))
    print(f"Created {path}")
    return 0


def _report(results, dry_run: bool, verbose: bool) -> int:
    failed = 0
    for r in results:
        name = r.path.name
        if r.error:
            failed += 1
            print(f"FAIL {name}: {r.error}")
            continue
        if r.copy is not None:
            name = f"{name} (copy: {r.copy})"
        if not r.applied:
            if verbose or r.copy is not None:
                print(f"  ok {name} (at {_short(r.start)})")
            continue
        verb = "would move" if dry_run else "moved"
        print(f"{'DRY ' if dry_run else ''}{name}: {verb} {_short(r.start)} -> {_short(r.end)} "
              f"via {len(r.applied)} revision(s)")
        if dry_run or verbose:
            for ch in r.changes:
                print(f"      {ch.describe()}")
    moved = sum(1 for r in results if r.applied and not r.error)
    print(f"\n{len(results)} file(s): {moved} {'to change' if dry_run else 'changed'}, {failed} failed")
    return 1 if failed else 0


def _migrate(args, direction: str) -> int:
    cfg = load_config(args.config)
    rf = _rf(cfg)
    # `rectifits upgrade data/a.fits` means "upgrade this file to head".
    if direction == "up" and args.target != "head" and Path(args.target).exists():
        args.files = [args.target, *args.files]
        args.target = "head"
    files = cfg.resolve_files(args.files)
    if not files:
        print("No files matched", file=sys.stderr)
        return 1
    copy_to = Path(args.copy_to) if args.copy_to else None
    if copy_to is not None and args.backup:
        print("--backup and --copy-to don't combine: with --copy-to the original is never changed", file=sys.stderr)
        return 2
    results = runner.migrate(cfg, rf, files, args.target, direction, dry_run=args.dry_run,
                             backup=args.backup, copy_to=copy_to)
    return _report(results, args.dry_run, args.verbose)


def cmd_upgrade(args) -> int:
    return _migrate(args, "up")


def cmd_downgrade(args) -> int:
    return _migrate(args, "down")


def cmd_current(args) -> int:
    cfg = load_config(args.config)
    rf = _rf(cfg)
    graph = rf.graph
    store = StampStore(cfg)
    counts: Counter[str] = Counter()
    for path in cfg.resolve_files(args.files):
        try:
            with adapter_for(path, writable=False, stamp_key=cfg.stamp_key or rf.stamp_key) as a:
                rev = runner.current_revision(rf, store, path, a)
            label = _short(rev) + ("" if rev is None or rev in graph.revs else " (unknown!)")
        except Exception as e:
            label = f"error: {type(e).__name__}: {e}"
        counts[label] += 1
        if args.verbose:
            print(f"{label:<14} {path}")
    heads = {_short(h) for h in graph.heads}
    print("\nrevision        files")
    for label, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"{label:<14} {n:>6}{'   (head)' if label in heads else ''}")
    return 0


def cmd_history(args) -> int:
    cfg = load_config(args.config)
    graph = _rf(cfg).graph
    heads = set(graph.heads)
    for rid in reversed(graph._order):
        r = graph.revs[rid]
        down = ", ".join(_short(d) for d in r.down) or "base"
        tags = []
        if rid in heads:
            tags.append("head")
        if r.is_merge:
            tags.append("merge")
        if r.downgrade is None:
            tags.append("irreversible")
        tag = f" ({', '.join(tags)})" if tags else ""
        print(f"{down} -> {_short(rid)}{tag}  {r.message}  [{r.path.name}]")
    return 0


def cmd_heads(args) -> int:
    cfg = load_config(args.config)
    for h in _rf(cfg).graph.heads:
        print(h)
    return 0


def cmd_stamp(args) -> int:
    cfg = load_config(args.config)
    files = cfg.resolve_files(args.files)
    results = runner.stamp(cfg, _rf(cfg), files, args.target)
    bad = 0
    for r in results:
        if r.error:
            bad += 1
            print(f"FAIL {r.path.name}: {r.error}")
        else:
            print(f"{r.path.name}: {_short(r.start)} -> {_short(r.end)}")
    return 1 if bad else 0


# -- parser -------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rectifits", description="Versioned migrations for FITS/HDF5 headers.")
    p.add_argument("-c", "--config", help=f"path to {CONFIG_NAME} (default: search upwards)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="create rectifits.toml and a versions directory")
    s.add_argument("directory", nargs="?", default=".")
    s.add_argument("--stamp", choices=["file", "sidecar", "both"], default="file")
    s.set_defaults(fn=cmd_init)

    s = sub.add_parser("revision", help="create a new revision script")
    s.add_argument("-m", "--message", required=True)
    s.add_argument("--yaml", action="store_true", help="write a declarative YAML revision")
    s.add_argument("--head", help="parent revision (default: the single current head)")
    s.set_defaults(fn=cmd_revision)

    s = sub.add_parser("merge", help="create a revision joining two or more heads")
    s.add_argument("revisions", nargs="*")
    s.add_argument("-m", "--message")
    s.set_defaults(fn=cmd_merge)

    for name, fn, default in (("upgrade", cmd_upgrade, "head"), ("downgrade", cmd_downgrade, None)):
        s = sub.add_parser(name, help=f"{name} files to a revision")
        if default:
            s.add_argument("target", nargs="?", default=default, help="revision, 'head', or +N")
        else:
            s.add_argument("target", help="revision, 'base', or -N")
        s.add_argument("files", nargs="*", help="files (default: the configured globs)")
        s.add_argument("-n", "--dry-run", action="store_true", help="show changes without writing")
        s.add_argument("--backup", action="store_true",
                       help="keep a .bak copy of each changed file (never overwrites an earlier one)")
        s.add_argument("--copy-to", metavar="DIR",
                       help=f"copy each file into DIR (same name) and {name} the copy; "
                            "the original is left untouched (default: work in place)")
        s.add_argument("-v", "--verbose", action="store_true")
        s.set_defaults(fn=fn)

    s = sub.add_parser("current", help="show how many files sit at each revision")
    s.add_argument("files", nargs="*")
    s.add_argument("-v", "--verbose", action="store_true", help="list every file")
    s.set_defaults(fn=cmd_current)

    s = sub.add_parser("history", help="list revisions, newest first")
    s.set_defaults(fn=cmd_history)

    s = sub.add_parser("heads", help="list head revisions")
    s.set_defaults(fn=cmd_heads)

    s = sub.add_parser("stamp", help="set files' revision without running migrations")
    s.add_argument("target")
    s.add_argument("files", nargs="*")
    s.set_defaults(fn=cmd_stamp)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    # Before Python 3.12, argparse stops filling `files` at the first option, so
    # "upgrade head --copy-to out a.fits" left "a.fits" over. Take such leftovers as files.
    if extra:
        if not hasattr(args, "files") or any(e.startswith("-") for e in extra):
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        args.files = list(args.files) + extra
    try:
        return args.fn(args)
    except (RevisionError, FileNotFoundError, ValueError, LookupError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
