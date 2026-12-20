#!/usr/bin/env python3
"""Shared output-writing helpers with one explicit overwrite convention.

Every pipeline script routes its writes through this module, so a single rule
decides whether existing results may be replaced:

    default       refuse to replace an existing output (raise OutputExistsError)
    --overwrite   replace it, after copying the previous file to <name>.bak
    --no-backup   replace it without keeping the .bak copy
    --dry-run     report what would be created or replaced; write nothing

Rationale: a stale figure or table is more dangerous than a missing one. When
a preprocessing change invalidates an output, the script must fail loudly
rather than silently publish a number that looks current but is not.

Typical use inside a script:

    from io_utils import OutputPolicy, add_output_args

    ap = argparse.ArgumentParser()
    ...existing arguments...
    add_output_args(ap)
    args = ap.parse_args()
    policy = OutputPolicy.from_args(args)

    policy.ensure_dir(args.outdir)
    policy.write_csv(master, args.outdir / "master.csv", index=True)
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd


class OutputExistsError(FileExistsError):
    """Raised when an output exists and --overwrite was not supplied."""


def add_output_args(parser) -> None:
    """Add the shared output-handling flags to an existing argument parser."""
    group = parser.add_argument_group("output handling")
    group.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Replace existing outputs. Without this flag the script stops if a "
            "target file already exists, so stale results are never published "
            "silently."
        ),
    )
    group.add_argument(
        "--no-backup",
        action="store_true",
        help=(
            "When replacing, do not keep a <name>.bak copy of the previous file. "
            "The backup is written by default."
        ),
    )
    group.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Report the outputs that would be created or replaced, then exit "
            "without writing anything."
        ),
    )


@dataclass
class OutputPolicy:
    """Decides whether a given output path may be written."""

    overwrite: bool = False
    backup: bool = True
    dry_run: bool = False

    # Paths already reported by preflight(), so a dry run lists each output
    # once instead of once per preflight call plus once per writer.
    _reported: set = field(default_factory=set, repr=False, compare=False)

    def _report(self, path: Path, message: str) -> None:
        key = str(path)
        if key in self._reported:
            return
        self._reported.add(key)
        print(message, flush=True)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def from_args(cls, args) -> "OutputPolicy":
        """Build a policy from parsed argparse arguments."""
        return cls(
            overwrite=bool(getattr(args, "overwrite", False)),
            backup=not bool(getattr(args, "no_backup", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
        )

    # ------------------------------------------------------------------
    # Pre-flight checks
    # ------------------------------------------------------------------
    def preflight(self, paths: Iterable[Path], kind: str = "output") -> None:
        """Raise before expensive work if any target exists and may not be replaced.

        Call this *before* training or long computation, so a refused overwrite
        costs seconds rather than an hour.
        """
        existing = [Path(p) for p in paths if Path(p).exists()]
        if not existing:
            return

        if self.dry_run:
            for path in existing:
                self._report(path, f"[dry-run] would replace {kind}: {path}")
            return

        if not self.overwrite:
            listing = "\n  ".join(str(p) for p in existing)
            raise OutputExistsError(
                f"Refusing to replace existing {kind}(s):\n  {listing}\n"
                "Re-run with --overwrite to replace them, or write to a new "
                "output directory."
            )

    def ensure_dir(self, path: Path, require_empty: bool = False) -> Path:
        """Create an output directory, optionally refusing a non-empty one."""
        path = Path(path)

        if require_empty and path.exists() and not self.overwrite:
            existing = list(path.iterdir())
            if existing:
                raise OutputExistsError(
                    f"Output directory is not empty ({len(existing)} item(s)): {path}\n"
                    "Use a new directory, or pass --overwrite to reuse this one."
                )

        if self.dry_run:
            print(f"[dry-run] would use directory: {path}", flush=True)
            return path

        path.mkdir(parents=True, exist_ok=True)
        return path

    # ------------------------------------------------------------------
    # Core gate
    # ------------------------------------------------------------------
    def resolve(self, path: Path, kind: str = "output") -> bool:
        """Return True if `path` should now be written, backing up if needed."""
        path = Path(path)
        exists = path.exists()

        if self.dry_run:
            action = "replace" if exists else "create"
            self._report(path, f"[dry-run] would {action} {kind}: {path}")
            return False

        if exists:
            if not self.overwrite:
                raise OutputExistsError(
                    f"Refusing to overwrite existing {kind}: {path}\n"
                    "Re-run with --overwrite to replace it, or choose a new "
                    "output path."
                )
            if self.backup and path.is_file():
                backup_path = path.with_name(path.name + ".bak")
                shutil.copy2(path, backup_path)
                print(f"backup: {path} -> {backup_path.name}", flush=True)

        return True

    # ------------------------------------------------------------------
    # Writers (all atomic: write to .tmp, then os.replace)
    # ------------------------------------------------------------------
    def write_csv(self, frame: pd.DataFrame, path: Path, **kwargs) -> Path:
        path = Path(path)
        if not self.resolve(path, "table"):
            return path
        path.parent.mkdir(parents=True, exist_ok=True)

        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            frame.to_csv(tmp, **kwargs)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        print(f"wrote {path}", flush=True)
        return path

    def write_json(self, payload: Mapping, path: Path, **kwargs) -> Path:
        path = Path(path)
        if not self.resolve(path, "JSON"):
            return path
        path.parent.mkdir(parents=True, exist_ok=True)

        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            tmp.write_text(
                json.dumps(payload, indent=2, **kwargs) + "\n", encoding="utf-8"
            )
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        print(f"wrote {path}", flush=True)
        return path

    def save_figure(self, fig, path: Path, **kwargs) -> Path:
        path = Path(path)
        if not self.resolve(path, "figure"):
            return path
        path.parent.mkdir(parents=True, exist_ok=True)

        # Keep the real suffix last so Matplotlib selects the right backend
        # writer: fig.tmp.png rather than fig.png.tmp.
        tmp = path.with_name(path.stem + ".tmp" + path.suffix)
        try:
            fig.savefig(tmp, **kwargs)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
        print(f"saved figure {path}", flush=True)
        return path
