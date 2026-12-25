"""Recursively check PCAP/PCAPNG files with the DarkFlow CLI.

python data/_traces/_raw/check_darkflow_pcaps.py /path/to/dataset --report result.csv

A file is counted as problematic when DarkFlow exits non-zero or reports its
known truncated-final-record warning. Execution failures/timeouts are reported
separately because they do not prove that the capture itself is corrupt.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR.parent.parent
DEFAULT_BINARY = DATA_DIR / "darkflow" / "target" / "release" / "darkflow"
DEFAULT_INPUT_DIR = SCRIPT_DIR / "ISCX-Tor-NonTor-2017"
PCAP_SUFFIXES = {".pcap", ".pcapng", ".cap"}
TRUNCATED_TAIL_MARKER = "Capture file ends inside the record"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use DarkFlow to count problematic PCAP/PCAPNG files."
    )
    parser.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=None,
        metavar="DIRECTORY",
        help="Directory to scan recursively (default: built-in path)",
    )
    parser.add_argument(
        "--binary",
        type=Path,
        default=DEFAULT_BINARY,
        help=f"DarkFlow executable (default: {DEFAULT_BINARY})",
    )
    parser.add_argument(
        "--input-dir",
        dest="input_dir_option",
        type=Path,
        default=None,
        help="Directory to scan (overrides positional DIRECTORY)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="DarkFlow worker threads per file (default: 1)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=0,
        help="Per-file timeout in seconds; 0 means no timeout (default: 0)",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("darkflow_pcap_check.csv"),
        help="CSV report path (default: ./darkflow_pcap_check.csv)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print one progress line per file.",
    )

    args = parser.parse_args()
    if args.threads < 1 or args.threads > 255:
        parser.error("--threads must be between 1 and 255")
    if args.timeout < 0:
        parser.error("--timeout cannot be negative")

    return args


def collect_pcaps(root: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in PCAP_SUFFIXES
        ),
        key=lambda path: str(path).lower(),
    )


def short_error(stderr: str, returncode: int) -> str:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]

    if not lines:
        return f"DarkFlow exited with status {returncode} (no stderr output)"

    keywords = (
        "corrupt",
        "not a pcap",
        "cannot read",
        "capture ends",
        "read failed",
        "invalid",
        "error",
        "failed",
    )
    for line in reversed(lines):
        if any(word in line.lower() for word in keywords):
            return line[:1000]

    return lines[-1][:1000]


def check_one(
    binary: Path,
    pcap: Path,
    threads: int,
    timeout: float,
) -> dict[str, Any]:
    command = [
        str(binary),
        "-f",
        "basic",
        "-o",
        "print",
        "--threads",
        str(threads),
        "pcap",
        str(pcap),
    ]

    env = os.environ.copy()
    # Force warning-level logs so truncated-final-record
    # warnings can be detected reliably.
    env["RUST_LOG"] = "warn"

    try:
        completed = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env=env,
            timeout=timeout if timeout > 0 else None,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "file": str(pcap),
            "status": "TIMEOUT",
            "returncode": "",
            "detail": (f"Timed out after {timeout:g} seconds; result is inconclusive"),
            "stderr": "",
        }
    except OSError as exc:
        return {
            "file": str(pcap),
            "status": "RUN_ERROR",
            "returncode": "",
            "detail": f"Could not start DarkFlow: {exc}",
            "stderr": "",
        }

    stderr = completed.stderr or ""
    truncated_lines = [
        line.strip() for line in stderr.splitlines() if TRUNCATED_TAIL_MARKER in line
    ]
    if completed.returncode != 0:
        status = "BAD_EXIT"
        detail = short_error(
            stderr,
            completed.returncode,
        )
    elif truncated_lines:
        status = "BAD_TRUNCATED_TAIL"
        detail = truncated_lines[-1][:1000]
    else:
        status = "OK"
        detail = "Parsed successfully; no truncated-tail warning"

    return {
        "file": str(pcap),
        "status": status,
        "returncode": completed.returncode,
        "detail": detail,
        "stderr": stderr[-4000:],
    }


def write_report(
    report_path: Path,
    results: list[dict[str, Any]],
) -> None:
    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with report_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "file",
                "status",
                "returncode",
                "detail",
                "stderr",
            ],
        )

        writer.writeheader()
        writer.writerows(results)


def main() -> int:
    args = parse_args()
    binary = args.binary.expanduser().resolve()
    input_dir = (
        (args.input_dir_option or args.directory or DEFAULT_INPUT_DIR)
        .expanduser()
        .resolve()
    )

    if not binary.is_file() or not os.access(binary, os.X_OK):
        print(
            f"ERROR: DarkFlow binary not found or not executable: {binary}",
            file=sys.stderr,
        )
        return 2
    if not input_dir.is_dir():
        print(
            f"ERROR: input directory not found: {input_dir}",
            file=sys.stderr,
        )
        return 2

    pcaps = collect_pcaps(input_dir)
    if not pcaps:
        print(f"No .pcap/.pcapng/.cap files found under: {input_dir}")
        return 2

    print(f"DarkFlow : {binary}")
    print(f"Input    : {input_dir}")
    print(f"Files    : {len(pcaps)}")
    print()

    results: list[dict[str, Any]] = []
    for index, pcap in enumerate(pcaps, start=1):
        result = check_one(
            binary,
            pcap,
            args.threads,
            args.timeout,
        )
        results.append(result)
        if not args.quiet:
            print(
                f"[{index:>5}/{len(pcaps)}] {result['status']:<20} {pcap}",
                flush=True,
            )

    bad_statuses = {
        "BAD_EXIT",
        "BAD_TRUNCATED_TAIL",
    }
    execution_statuses = {
        "TIMEOUT",
        "RUN_ERROR",
    }
    bad = [row for row in results if row["status"] in bad_statuses]
    execution_errors = [row for row in results if row["status"] in execution_statuses]
    ok = [row for row in results if row["status"] == "OK"]
    truncated = [row for row in results if row["status"] == "BAD_TRUNCATED_TAIL"]
    parse_errors = [row for row in results if row["status"] == "BAD_EXIT"]
    write_report(
        args.report,
        results,
    )

    print("\n========== Summary ==========")
    print(f"PCAP files scanned : {len(pcaps)}")
    print(f"Normal             : {len(ok)}")
    print(f"Problematic        : {len(bad)}")
    print(f"  - truncated tail : {len(truncated)}")
    print(f"  - parse/error    : {len(parse_errors)}")
    print(f"Execution unknown  : {len(execution_errors)}")
    print(f"CSV report         : {args.report.resolve()}")
    if bad:
        print("\n========== Problematic files ==========")
        for row in bad:
            print(f"[{row['status']}] {row['file']}")
            print(f"    {row['detail']}")
    if execution_errors:
        print("\n========== Files not conclusively checked ==========")
        for row in execution_errors:
            print(f"[{row['status']}] {row['file']}")
            print(f"    {row['detail']}")

    # Exit codes:
    # 0: All checked files are clean.
    # 1: At least one problematic capture.
    # 2: Execution failures/timeouts make the scan incomplete.
    if execution_errors:
        return 2
    if bad:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
