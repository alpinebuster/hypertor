"""Run namespaces shared by launchers; never allocate data caches here."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path


def new_run_id() -> str:
    return f"{datetime.now().astimezone():%Y%m%d_%H%M%S_%f}_{os.getpid()}"


def allocate_run_directory(root: str | Path, *, prefix: str = "") -> Path:
    """Atomically allocate a fresh child under a run collection directory."""
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    while True:
        path = root / (prefix + new_run_id())
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path


def claim_run_directory(path: str | Path, *, marker: str = ".run-started",
                        allowed: tuple[str, ...] = ()) -> Path:
    """Claim an exact output once, permitting only launcher-owned files.

    The exclusive marker also prevents two simultaneous starts in an empty
    directory. Failed runs remain claimed: never silently overwrite them.
    """
    path = Path(path).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    existing = sorted(p.name for p in path.iterdir() if p.name not in allowed)
    if existing:
        raise FileExistsError(f"Run directory is already in use: {path} ({', '.join(existing)})")
    with (path / marker).open("x", encoding="utf-8") as handle:
        handle.write(new_run_id() + "\n")
    return path


def resolve_output_dir(root: str | Path, *, exact: bool = False) -> Path:
    """Normal CLI invocations create new runs; orchestrated jobs use exact paths."""
    root = Path(root).expanduser().resolve()
    return root if exact else allocate_run_directory(root / "runs")


def lock_training_directory(path: str | Path) -> None:
    """Hold a nonblocking interprocess lock until the trainer exits."""
    import atexit
    import fcntl

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    handle = (path / ".train.lock").open("a", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError(f"Training already running in {path}") from None
    atexit.register(handle.close)
