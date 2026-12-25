"""Safely clean HyperTor experiment results and generated caches.

Usage (run from any working directory)::

    python scripts/clean_experiments.py --results          # preview results cleanup
    python scripts/clean_experiments.py --cache            # preview cache cleanup
    python scripts/clean_experiments.py --all              # preview both
    python scripts/clean_experiments.py --results --yes    # actually delete results
    python scripts/clean_experiments.py --cache --yes      # actually delete cache
    python scripts/clean_experiments.py --all --yes        # actually delete both

The default is a dry-run. Raw PCAPs, source datasets, pretrained checkpoints,
third-party source trees, and files outside the selected output/cache targets
are never recursively swept.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
from dataclasses import dataclass
from typing import Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("cicdarknet", "tcub", "safesurf2025", "sc")
EXPERIMENT_MODELS = (
    "HyperTransformer",
    "LEXNet",
    "MAML",
    "MetaRockETC",
    "NetMamba",
    "NetMambaPlus",
    "ProtoNet",
)
MARKER_FILES = {".gitignore", ".gitkeep"}
CACHE_DIR_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
WALK_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "download",
    # These are vendored third-party source trees; do not sweep their internals.
    "mamba-1p1p1",
}


@dataclass(frozen=True)
class Target:
    path: Path
    category: str
    preserve_markers: bool = False
    reason: str = ""


def _absolute(path: Path) -> Path:
    """Normalize a path without following a final symlink."""
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _add_target(
    targets: dict[tuple[str, str], Target],
    path: Path,
    category: str,
    *,
    preserve_markers: bool = False,
    reason: str = "",
) -> None:
    path = _absolute(path)
    key = (category, os.path.normcase(str(path)))
    targets.setdefault(
        key,
        Target(
            path=path,
            category=category,
            preserve_markers=preserve_markers,
            reason=reason,
        ),
    )


def _walk_named_dirs(base: Path, names: set[str]) -> Iterable[Path]:
    """Find matching directories without following symlinks or vendor trees."""
    if not base.is_dir() or base.is_symlink():
        return
    for current, dirs, _files in os.walk(base, topdown=True, followlinks=False):
        current_path = Path(current)
        dirs[:] = sorted(
            name
            for name in dirs
            if name not in WALK_SKIP_DIRS and not (current_path / name).is_symlink()
        )
        matched = [name for name in dirs if name in names]
        for name in matched:
            candidate = current_path / name
            yield candidate
            # Do not traverse a cache directory after selecting it.
            dirs.remove(name)


def collect_targets(
    root: Path,
    *,
    results: bool,
    cache: bool,
    result_root: Path | None = None,
    cache_root: Path | None = None,
) -> list[Target]:
    """Return a deduplicated list of narrowly-scoped cleanup targets."""
    root = _absolute(root)
    data_root = root / "data"
    result_root = (
        _absolute(result_root if result_root.is_absolute() else root / result_root)
        if result_root
        else root / "results"
    )
    cache_root = (
        _absolute(cache_root if cache_root.is_absolute() else root / cache_root)
        if cache_root
        else data_root
    )
    targets: dict[tuple[str, str], Target] = {}

    if results:
        # Shared experiment launchers write under ROOT/results.
        _add_target(
            targets,
            root / "results",
            "results",
            reason="shared experiment outputs/logs",
        )
        # Direct-script defaults used when a baseline is launched by itself.
        for name in ("maml_results", "protonet_results", "metarocketc_results"):
            _add_target(
                targets, root / name, "results", reason="baseline default output"
            )

        # Older HyperTor examples store model logs under data/<dataset>/logs.
        for dataset in DATASETS:
            _add_target(
                targets,
                data_root / dataset / "logs",
                "results",
                reason=f"{dataset} training logs",
            )

        # Keep generated plot outputs clean while preserving tracked placeholders.
        _add_target(
            targets,
            data_root / "plot" / "results",
            "results",
            preserve_markers=True,
            reason="generated plots (preserve .gitignore/.gitkeep)",
        )

        # Direct invocation from an experiment directory may use local defaults.
        exp_root = data_root / "exps"
        local_output_names = {
            "results",
            "maml_results",
            "protonet_results",
            "metarocketc_results",
        }
        for model in EXPERIMENT_MODELS:
            model_root = exp_root / model
            for name in sorted(local_output_names):
                _add_target(
                    targets,
                    model_root / name,
                    "results",
                    reason=f"{model} local output",
                )

        # Supervised baselines also write results next to their source scripts.
        _add_target(
            targets,
            exp_root / "supervised" / "results",
            "results",
            reason="supervised local output",
        )
        # Optional explicit result root; the default ROOT/results is already added.
        if result_root != root / "results":
            _add_target(
                targets,
                result_root,
                "results",
                reason="user-specified --result-root",
            )

    if cache:
        # Comparison and HyperTor scripts use <cache-root>/<dataset>/cache.
        for dataset in DATASETS:
            _add_target(
                targets,
                cache_root / dataset / "cache",
                "cache",
                reason=f"{dataset} processed-flow/feature cache",
            )

        # Legacy/direct-PCAP configurations can put the PCAP namespace directly
        # below the cache root instead of a per-dataset cache directory.
        _add_target(
            targets,
            cache_root / "pcap",
            "cache",
            reason="direct-PCAP raw-flow cache namespace",
        )

        # The old trace tree contains explicit cache/ directories. Only those
        # directories are selected; the surrounding trace/PCAP data is untouched.
        traces_root = data_root / "_traces"
        for path in _walk_named_dirs(traces_root, {"cache"}):
            _add_target(
                targets,
                path,
                "cache",
                preserve_markers=True,
                reason="trace-local generated cache (preserve markers)",
            )

        # Python/test tooling caches are safe to regenerate. Do not walk into
        # vendored Mamba source trees or .git/virtualenv directories.
        for path in _walk_named_dirs(root, CACHE_DIR_NAMES):
            _add_target(targets, path, "cache", reason="Python/test cache")

        # If the caller explicitly points at a dedicated directory named cache,
        # allow clearing that exact directory (but never the project/data root).
        if cache_root.name.lower() in {"cache", "caches"}:
            _add_target(
                targets,
                cache_root,
                "cache",
                reason="explicitly selected dedicated --cache-root",
            )

    ordered = sorted(
        targets.values(),
        key=lambda item: (item.category, len(item.path.parts), str(item.path)),
    )
    # If a parent output root is selected, do not count/delete its child targets
    # separately (for example ROOT/results plus a custom ROOT/results/ablation).
    pruned: list[Target] = []
    for target in ordered:
        if any(
            parent.category == target.category
            and parent.path != target.path
            and _is_within(target.path, parent.path)
            for parent in pruned
        ):
            continue
        pruned.append(target)
    return pruned


def directory_size(path: Path, *, preserve_markers: bool = False) -> int:
    if path.is_symlink():
        try:
            return path.lstat().st_size
        except OSError:
            return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    if not path.is_dir():
        return 0
    total = 0
    for current, dirs, files in os.walk(path, topdown=True, followlinks=False):
        current_path = Path(current)
        if current_path == path and preserve_markers:
            files = [name for name in files if name not in MARKER_FILES]
        for name in files:
            try:
                total += (current_path / name).lstat().st_size
            except OSError:
                pass
        for name in dirs:
            candidate = current_path / name
            try:
                if candidate.is_symlink():
                    total += candidate.lstat().st_size
            except OSError:
                pass
    return total


def _guard_target(path: Path, project_root: Path) -> None:
    """Refuse obviously dangerous targets such as /, HOME, or the project root."""
    path = _absolute(path)
    project_root = _absolute(project_root)
    forbidden = {
        Path(path.anchor),
        Path.home().absolute(),
        project_root,
        project_root / "data",
    }
    if path in forbidden:
        raise ValueError(f"Refusing to clean protected directory: {path}")
    if path in project_root.parents:
        raise ValueError(f"Refusing to clean an ancestor of the project: {path}")
    if not path.name:
        raise ValueError(f"Refusing to clean filesystem root: {path}")


def _remove_path(path: Path) -> None:
    # Unlink a symlink itself; never follow it into an external directory.
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path)


def _clear_preserving_markers(path: Path) -> None:
    if path.is_symlink():
        path.unlink(missing_ok=True)
        return
    if not path.is_dir():
        _remove_path(path)
        return
    for child in path.iterdir():
        if child.name in MARKER_FILES:
            continue
        _remove_path(child)


def _format_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"


def find_active_pid_files(paths: Iterable[Path]) -> list[tuple[Path, int]]:
    """Find live PIDs recorded by the background experiment command files."""
    found: list[tuple[Path, int]] = []
    visited: set[str] = set()
    for base in paths:
        base = _absolute(base)
        if not base.exists() or base.is_symlink():
            continue
        if base.is_file():
            candidates = [base] if base.suffix == ".pid" else []
        else:
            candidates = []
            for current, dirs, files in os.walk(base, topdown=True, followlinks=False):
                dirs[:] = [
                    name
                    for name in dirs
                    if name not in WALK_SKIP_DIRS
                    and not (Path(current) / name).is_symlink()
                ]
                candidates.extend(
                    Path(current) / name for name in files if name.endswith(".pid")
                )
        for pid_file in candidates:
            key = os.path.normcase(str(pid_file))
            if key in visited:
                continue
            visited.add(key)
            try:
                raw = pid_file.read_text(encoding="utf-8").strip()
                pid = int(raw)
                if pid <= 0:
                    continue
                os.kill(pid, 0)
            except ProcessLookupError:
                continue
            except PermissionError:
                # A process owned by another user is still alive.
                pass
            except (OSError, ValueError, UnicodeError):
                continue
            found.append((pid_file, pid))
    return found


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Clean HyperTor experiment results and generated caches."
    )
    p.add_argument(
        "--results", action="store_true", help="clean experiment results/logs"
    )
    p.add_argument("--cache", action="store_true", help="clean generated caches")
    p.add_argument("--all", action="store_true", help="clean both results and caches")
    p.add_argument(
        "--yes",
        action="store_true",
        help="perform deletion; without this flag the script only previews targets",
    )
    p.add_argument(
        "--force-running",
        action="store_true",
        help="allow cleanup even when live PIDs are recorded in experiment .pid files",
    )
    p.add_argument(
        "--root",
        type=Path,
        default=PROJECT_ROOT,
        help="project root (default: auto-detected)",
    )
    p.add_argument(
        "--result-root",
        type=Path,
        default=None,
        help="additional result directory to clean (default also cleans <root>/results)",
    )
    p.add_argument(
        "--cache-root",
        type=Path,
        default=None,
        help="cache base used by experiment launchers (default: <root>/data)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if not (args.results or args.cache or args.all):
        parser().error("choose --results, --cache, or --all")

    root = _absolute(args.root)
    if not root.is_dir():
        parser().error(f"project root does not exist: {root}")

    do_results = bool(args.results or args.all)
    do_cache = bool(args.cache or args.all)
    targets = collect_targets(
        root,
        results=do_results,
        cache=do_cache,
        result_root=args.result_root,
        cache_root=args.cache_root,
    )
    existing = [
        target for target in targets if target.path.exists() or target.path.is_symlink()
    ]

    # Background command files created by run_experiments.py write one .pid per
    # job. Protect both result files and shared caches while those jobs are live.
    pid_scan_roots = [
        root / "results",
        root / "data" / "exps" / "supervised" / "results",
    ]
    if args.result_root is not None:
        pid_scan_roots.append(args.result_root)
    active_pids = find_active_pid_files(pid_scan_roots)
    if active_pids and not args.force_running:
        print(
            "[REFUSED] active experiment PID(s) detected; stop them before cleanup:",
            file=sys.stderr,
        )
        for pid_file, pid in active_pids:
            print(f"  pid={pid} file={pid_file}", file=sys.stderr)
        print(
            "Use --force-running only if you intentionally want to clean files used by live jobs.",
            file=sys.stderr,
        )
        return 2

    print(f"Project root: {root}")
    print("Mode: DELETE" if args.yes else "Mode: DRY-RUN (nothing will be deleted)")
    if not existing:
        print("No matching cleanup targets found.")
        return 0

    total_size = 0
    try:
        for target in existing:
            _guard_target(target.path, root)
    except ValueError as exc:
        print(f"[REFUSED] {exc}", file=sys.stderr)
        return 2

    for target in existing:
        size = directory_size(target.path, preserve_markers=target.preserve_markers)
        total_size += size
        suffix = " (preserve .gitignore/.gitkeep)" if target.preserve_markers else ""
        print(
            f"[{target.category.upper():7}] {target.path}  {_format_size(size)}{suffix}"
        )
        if target.reason:
            print(f"          {target.reason}")

    print(f"Targets: {len(existing)} | reclaimable size: {_format_size(total_size)}")
    if not args.yes:
        print("Preview only. Re-run with --yes to perform the deletion.")
        return 0

    deleted = 0
    errors = 0
    for target in existing:
        try:
            if target.preserve_markers:
                _clear_preserving_markers(target.path)
            else:
                _remove_path(target.path)
            deleted += 1
            print(f"[DELETED] {target.path}")
        except OSError as exc:
            errors += 1
            print(f"[ERROR] {target.path}: {exc}", file=sys.stderr)

    print(f"Finished: {deleted} target(s) cleaned, {errors} error(s).")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
