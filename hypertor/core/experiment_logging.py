"""Shared timestamped logging for HyperTor and baseline experiment scripts."""

from __future__ import annotations

import atexit
import json
import logging
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Mapping


_LOCK = threading.RLock()
_ACTIVE = None


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


class _TeeStream:
    def __init__(self, original, log_file):
        self.original = original
        self.log_file = log_file
        self.pending = ""
        self.lock = _LOCK

    @property
    def encoding(self):
        return getattr(self.original, "encoding", "utf-8")

    @property
    def errors(self):
        return getattr(self.original, "errors", "replace")

    def write(self, value):
        if not isinstance(value, str):
            value = str(value)
        if not value:
            return 0
        with self.lock:
            written = self.original.write(value)
            self.pending += value
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                self.log_file.write(f"[{_timestamp()}] {line}\n")
            return len(value) if written is None else written

    def flush(self):
        with self.lock:
            if self.pending:
                self.log_file.write(f"[{_timestamp()}] {self.pending}")
                self.pending = ""
            try:
                self.original.flush()
            finally:
                self.log_file.flush()

    def fileno(self):
        return self.original.fileno()

    def isatty(self):
        return bool(getattr(self.original, "isatty", lambda: False)())

    def writable(self):
        return True


class _ActiveLogging:
    def __init__(self, log_path, log_file, old_stdout, old_stderr, stdout_tee, stderr_tee):
        self.log_path = log_path
        self.log_file = log_file
        self.old_stdout = old_stdout
        self.old_stderr = old_stderr
        self.stdout_tee = stdout_tee
        self.stderr_tee = stderr_tee

    def close(self):
        with _LOCK:
            if sys.stdout is self.stdout_tee:
                sys.stdout = self.old_stdout
            if sys.stderr is self.stderr_tee:
                sys.stderr = self.old_stderr
            root = logging.getLogger()
            for handler in root.handlers:
                if getattr(handler, "stream", None) is self.stderr_tee:
                    handler.setStream(self.old_stderr)
            self.stdout_tee.flush() if self.stdout_tee else None
            self.stderr_tee.flush()
            self.log_file.flush()
            self.log_file.close()


def configure_experiment_logging(
    log_path: str | Path,
    *,
    method: str,
    dataset: str,
    config: Mapping | None = None,
    capture_stdout: bool = True,
    level: int = logging.INFO,
) -> Path:
    """Create one Python-owned log and tee all process output into it.

    Shell launchers can therefore leave their stdout redirected by ``nohup``
    without creating a second shell-level tee log.
    """
    global _ACTIVE
    path = Path(log_path).expanduser().resolve()
    with _LOCK:
        if _ACTIVE is not None:
            if _ACTIVE.log_path == path:
                return path
            raise RuntimeError(
                f"experiment logging is already active at {_ACTIVE.log_path}; "
                "one experiment logger is supported per process"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        log_file = path.open("a", encoding="utf-8", buffering=1)
        old_stdout, old_stderr = sys.stdout, sys.stderr
        stdout_tee = _TeeStream(old_stdout, log_file) if capture_stdout else None
        stderr_tee = _TeeStream(old_stderr, log_file)
        if stdout_tee is not None:
            sys.stdout = stdout_tee
        sys.stderr = stderr_tee

        root = logging.getLogger()
        for handler in list(root.handlers):
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass
        root.setLevel(level)
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(
            logging.Formatter("%(levelname)s %(name)s | %(message)s")
        )
        root.addHandler(stream_handler)

        # Abseil may install a dedicated handler before main() is entered.
        try:
            from absl import logging as absl_logging

            absl_logger = absl_logging.get_absl_logger()
            for handler in absl_logger.handlers:
                if isinstance(handler, logging.StreamHandler):
                    handler.setStream(sys.stderr)
        except Exception:
            pass

        _ACTIVE = _ActiveLogging(
            path, log_file, old_stdout, old_stderr, stdout_tee, stderr_tee
        )
        atexit.register(_shutdown)

    logger = logging.getLogger("experiment")
    logger.info(
        "[EXPERIMENT START] method=%s dataset=%s log=%s",
        method,
        dataset,
        path,
    )
    if config is not None:
        logger.info("[CONFIG] %s", json.dumps(dict(config), sort_keys=True, default=str))
    return path


def _shutdown():
    global _ACTIVE
    active = _ACTIVE
    if active is None:
        return
    _ACTIVE = None
    try:
        active.close()
    except Exception:
        pass


def log_dataset_splits(
    dataset: str,
    splits: Mapping[str, Mapping],
    *,
    details: Mapping | None = None,
    logger: logging.Logger | None = None,
) -> None:
    logger = logger or logging.getLogger("experiment.dataset")
    logger.info("[DATASET] name=%s", dataset)
    for split_name, counts in splits.items():
        normalized = {str(label): int(count) for label, count in counts.items()}
        logger.info(
            "[DATA SPLIT] dataset=%s split=%s total_flows=%d class_counts=%s",
            dataset,
            split_name,
            sum(normalized.values()),
            json.dumps(normalized, sort_keys=True),
        )
    if details:
        logger.info(
            "[DATASET DETAILS] dataset=%s details=%s",
            dataset,
            json.dumps(dict(details), sort_keys=True, default=str),
        )


def log_result(result, *, logger: logging.Logger | None = None) -> None:
    logger = logger or logging.getLogger("experiment.result")
    logger.info("[RESULT] %s", json.dumps(result, sort_keys=True, default=str))
