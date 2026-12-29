"""
Compare Flow counts from three feature-extraction runs on every PCAP/PCAPNG:

  1) DarkFlow  -f cic       : CICFlowMeter-style statistical features
  2) DarkFlow  -f darkflow  : DarkFlow packet-sequence features
  3) RustiFlow -f cic       : CICFlowMeter-style statistical features

Each tool processes the same PCAP independently. The script counts exported
CSV data rows (excluding the header), then produces per-PCAP and total
pairwise comparisons.

No `--early-export` is passed: cumulative snapshots would export a Flow more
than once and inflate Flow counts.
"""

from __future__ import annotations

import argparse
import csv
import sys
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any


DEFAULT_PCAP_ROOT = Path("data/_traces/_raw/ISCX-Tor-NonTor-2017/Tor")


def set_csv_field_limit():
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10


set_csv_field_limit()


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return number


def positive_u8(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 255:
        raise argparse.ArgumentTypeError("must be in [1, 255]")
    return number


def resolve_binary(
    user_value: str | None,
    binary_name: str,
    source_dir_name: str,
) -> Path:
    """Resolve an explicitly supplied binary or common Cargo/PATH locations."""
    if user_value:
        candidate = Path(user_value).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        found = shutil.which(user_value)
        if found:
            return Path(found).resolve()
        raise FileNotFoundError(
            f"Cannot find {binary_name} binary: {user_value!r}. "
            f"Pass its full path with --{binary_name}-bin."
        )

    script_dir = Path(__file__).resolve().parent
    cwd = Path.cwd()
    candidates = [
        cwd / "target" / "release" / binary_name,
        cwd / source_dir_name / "target" / "release" / binary_name,
        script_dir / "target" / "release" / binary_name,
        script_dir / source_dir_name / "target" / "release" / binary_name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    found = shutil.which(binary_name)
    if found:
        return Path(found).resolve()

    raise FileNotFoundError(
        f"Cannot locate {binary_name}. Build it or pass "
        f"--{binary_name}-bin /absolute/path/to/{binary_name}."
    )


def count_csv_flows(csv_path: Path) -> int:
    """Count CSV records, excluding the first (header) record and blank lines."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Expected CSV was not created: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"CSV is empty (expected a header): {csv_path}")

        return sum(1 for row in reader if row)


def run_extraction(
    binary: Path,
    engine: str,
    feature_type: str,
    pcap: Path,
    csv_path: Path,
    log_path: Path,
    args: argparse.Namespace,
) -> tuple[int | None, str | None]:
    """Run one DarkFlow/RustiFlow extraction and return (Flow count, error)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    command = [
        str(binary),
        "-f",
        feature_type,
        "--active-timeout",
        str(args.active_timeout),
        "--idle-timeout",
        str(args.idle_timeout),
        "--expiration-check-interval",
        str(args.expiration_check_interval),
        "-o",
        "csv",
        "--header",
        "--export-path",
        str(csv_path),
    ]
    if args.threads is not None:
        command.extend(["--threads", str(args.threads)])
    command.extend(["pcap", str(pcap)])

    try:
        with log_path.open("w", encoding="utf-8") as log_file:
            completed = subprocess.run(
                command,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                check=False,
                text=True,
            )
    except OSError as exc:
        return None, f"Cannot start {engine}: {exc}"

    if completed.returncode != 0:
        return None, (
            f"{engine} exited with code {completed.returncode}; see log: {log_path}"
        )

    try:
        return count_csv_flows(csv_path), None
    except Exception as exc:
        return None, f"{engine} CSV count failed: {exc}; log: {log_path}"


def difference_and_status(
    left: int | None,
    right: int | None,
) -> tuple[int | str, str]:
    if left is None or right is None:
        return "", "UNAVAILABLE"
    difference = left - right
    return difference, "MATCH" if difference == 0 else "DIFF"


def process_pcap(
    pcap: Path,
    root: Path,
    output_dir: Path,
    darkflow_bin: Path,
    rustiflow_bin: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    relative = pcap.relative_to(root)
    output_relative = Path(str(relative) + ".csv")
    log_relative = Path(str(relative) + ".log")

    jobs = [
        (
            "darkflow_cic",
            darkflow_bin,
            "DarkFlow CIC",
            "cic",
        ),
        (
            "darkflow_sequence",
            darkflow_bin,
            "DarkFlow sequence",
            "darkflow",
        ),
        (
            "rustiflow_cic",
            rustiflow_bin,
            "RustiFlow CIC",
            "cic",
        ),
    ]

    counts: dict[str, int | None] = {}
    errors: list[str] = []
    paths: dict[str, str] = {}

    for output_key, binary, engine, feature_type in jobs:
        csv_path = output_dir / output_key / output_relative
        log_path = output_dir / "logs" / output_key / log_relative
        count, error = run_extraction(
            binary=binary,
            engine=engine,
            feature_type=feature_type,
            pcap=pcap,
            csv_path=csv_path,
            log_path=log_path,
            args=args,
        )
        counts[output_key] = count
        paths[f"{output_key}_csv"] = str(csv_path)
        paths[f"{output_key}_log"] = str(log_path)
        if error:
            errors.append(error)

    darkflow_cic = counts["darkflow_cic"]
    darkflow_sequence = counts["darkflow_sequence"]
    rustiflow_cic = counts["rustiflow_cic"]

    seq_minus_darkflow_cic, darkflow_internal_status = difference_and_status(
        darkflow_sequence, darkflow_cic
    )
    rusti_minus_darkflow_cic, rustiflow_vs_darkflow_status = difference_and_status(
        rustiflow_cic, darkflow_cic
    )
    rusti_minus_sequence, rustiflow_vs_sequence_status = difference_and_status(
        rustiflow_cic, darkflow_sequence
    )

    return {
        "pcap": str(relative),
        "run_status": "OK" if not errors else "ERROR",
        "darkflow_cic_flows": (darkflow_cic if darkflow_cic is not None else ""),
        "darkflow_sequence_flows": (
            darkflow_sequence if darkflow_sequence is not None else ""
        ),
        "rustiflow_cic_flows": (rustiflow_cic if rustiflow_cic is not None else ""),
        "darkflow_sequence_minus_darkflow_cic": seq_minus_darkflow_cic,
        "darkflow_internal_status": darkflow_internal_status,
        "rustiflow_cic_minus_darkflow_cic": rusti_minus_darkflow_cic,
        "rustiflow_vs_darkflow_cic_status": rustiflow_vs_darkflow_status,
        "rustiflow_cic_minus_darkflow_sequence": rusti_minus_sequence,
        "rustiflow_vs_sequence_status": rustiflow_vs_sequence_status,
        **paths,
        "error": " | ".join(errors),
    }


def pair_summary(
    rows: list[dict[str, Any]],
    left_key: str,
    right_key: str,
    status_key: str,
) -> dict[str, int]:
    valid = [row for row in rows if row[left_key] != "" and row[right_key] != ""]
    left_total = sum(int(row[left_key]) for row in valid)
    right_total = sum(int(row[right_key]) for row in valid)
    matches = sum(row[status_key] == "MATCH" for row in valid)
    return {
        "paired_pcaps": len(valid),
        "matches": matches,
        "different": len(valid) - matches,
        "left_total": left_total,
        "right_total": right_total,
        "left_minus_right": left_total - right_total,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Compare DarkFlow CIC, DarkFlow sequence, and RustiFlow CIC "
            "Flow counts on every PCAP/PCAPNG."
        )
    )
    parser.add_argument(
        "--pcap-root",
        type=Path,
        default=DEFAULT_PCAP_ROOT,
        help=f"PCAP root (default: {DEFAULT_PCAP_ROOT})",
    )
    parser.add_argument(
        "--darkflow-bin",
        default=None,
        help="DarkFlow executable path; auto-detect target/release/darkflow or PATH.",
    )
    parser.add_argument(
        "--rustiflow-bin",
        default=None,
        help="RustiFlow executable path; auto-detect target/release/rustiflow or PATH.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory; a timestamped directory is used if omitted.",
    )
    parser.add_argument(
        "--active-timeout",
        type=positive_int,
        default=3600,
        help="Active timeout in seconds (default: 3600).",
    )
    parser.add_argument(
        "--idle-timeout",
        type=nonnegative_int,
        default=120,
        help="Idle timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--expiration-check-interval",
        type=positive_int,
        default=60,
        help="Expiration scan interval in seconds (default: 60).",
    )
    parser.add_argument(
        "--threads",
        type=positive_u8,
        default=None,
        help="Same worker count for both tools (1-255); omit for each tool's default.",
    )
    parser.add_argument(
        "--jobs",
        type=positive_int,
        default=1,
        help=(
            "PCAPs processed concurrently (default: 1). "
            "Each PCAP launches three extraction runs sequentially."
        ),
    )
    args = parser.parse_args()

    root = args.pcap_root.expanduser().resolve()
    if not root.is_dir():
        parser.error(f"PCAP root does not exist or is not a directory: {root}")

    pcap_files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".pcap", ".pcapng"}
    )
    if not pcap_files:
        parser.error(f"No .pcap/.pcapng files found under: {root}")

    try:
        darkflow_bin = resolve_binary(args.darkflow_bin, "darkflow", "darkflow-main")
        rustiflow_bin = resolve_binary(
            args.rustiflow_bin, "rustiflow", "RustiFlow-main"
        )
    except FileNotFoundError as exc:
        parser.error(str(exc))

    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path.cwd() / f"darkflow_rustiflow_flow_counts_{stamp}"
    else:
        output_dir = args.output_dir.expanduser()

    output_dir = output_dir.resolve()
    if output_dir.exists():
        if not output_dir.is_dir():
            parser.error(f"Output path exists but is not a directory: {output_dir}")
        if any(output_dir.iterdir()):
            parser.error(
                f"Output directory is not empty: {output_dir}. "
                "Choose a new --output-dir to avoid overwriting previous results."
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] DarkFlow binary : {darkflow_bin}")
    print(f"[INFO] RustiFlow binary: {rustiflow_bin}")
    print(f"[INFO] PCAP root       : {root}")
    print(f"[INFO] PCAP files      : {len(pcap_files)}")
    print(f"[INFO] Output directory: {output_dir}")
    print(
        "[INFO] Shared settings: "
        f"active={args.active_timeout}s, idle={args.idle_timeout}s, "
        f"scan={args.expiration_check_interval}s, "
        f"threads={args.threads if args.threads is not None else 'tool defaults'}"
    )
    print("[INFO] early_export    : disabled for both tools")
    if args.jobs > 1 and args.threads is None:
        print(
            "[WARN] jobs > 1 with default worker counts can oversubscribe CPUs; "
            "consider setting --threads."
        )

    results: list[dict[str, Any]] = []
    total = len(pcap_files)

    def show_result(index: int, result: dict[str, Any]) -> None:
        print(
            f"[{index}/{total}] {result['run_status']:5s} {result['pcap']} "
            f"DF_CIC={result['darkflow_cic_flows']} "
            f"DF_SEQ={result['darkflow_sequence_flows']} "
            f"RF_CIC={result['rustiflow_cic_flows']} "
            f"DF_SEQ-DF_CIC={result['darkflow_sequence_minus_darkflow_cic']} "
            f"RF_CIC-DF_CIC={result['rustiflow_cic_minus_darkflow_cic']}"
        )

    if args.jobs == 1:
        for index, pcap in enumerate(pcap_files, 1):
            result = process_pcap(
                pcap, root, output_dir, darkflow_bin, rustiflow_bin, args
            )
            results.append(result)
            show_result(index, result)
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            future_to_pcap = {
                executor.submit(
                    process_pcap,
                    pcap,
                    root,
                    output_dir,
                    darkflow_bin,
                    rustiflow_bin,
                    args,
                ): pcap
                for pcap in pcap_files
            }
            completed_count = 0
            for future in as_completed(future_to_pcap):
                completed_count += 1
                pcap = future_to_pcap[future]
                try:
                    result = future.result()
                except Exception as exc:
                    relative = str(pcap.relative_to(root))
                    result = {
                        "pcap": relative,
                        "run_status": "ERROR",
                        "darkflow_cic_flows": "",
                        "darkflow_sequence_flows": "",
                        "rustiflow_cic_flows": "",
                        "darkflow_sequence_minus_darkflow_cic": "",
                        "darkflow_internal_status": "UNAVAILABLE",
                        "rustiflow_cic_minus_darkflow_cic": "",
                        "rustiflow_vs_darkflow_cic_status": "UNAVAILABLE",
                        "rustiflow_cic_minus_darkflow_sequence": "",
                        "rustiflow_vs_sequence_status": "UNAVAILABLE",
                        "darkflow_cic_csv": "",
                        "darkflow_cic_log": "",
                        "darkflow_sequence_csv": "",
                        "darkflow_sequence_log": "",
                        "rustiflow_cic_csv": "",
                        "rustiflow_cic_log": "",
                        "error": repr(exc),
                    }
                results.append(result)
                show_result(completed_count, result)

    results.sort(key=lambda item: item["pcap"])

    report_csv = output_dir / "flow_count_comparison.csv"
    columns = [
        "pcap",
        "run_status",
        "darkflow_cic_flows",
        "darkflow_sequence_flows",
        "rustiflow_cic_flows",
        "darkflow_sequence_minus_darkflow_cic",
        "darkflow_internal_status",
        "rustiflow_cic_minus_darkflow_cic",
        "rustiflow_vs_darkflow_cic_status",
        "rustiflow_cic_minus_darkflow_sequence",
        "rustiflow_vs_sequence_status",
        "darkflow_cic_csv",
        "darkflow_cic_log",
        "darkflow_sequence_csv",
        "darkflow_sequence_log",
        "rustiflow_cic_csv",
        "rustiflow_cic_log",
        "error",
    ]
    with report_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)

    successful_all = [
        row
        for row in results
        if row["darkflow_cic_flows"] != ""
        and row["darkflow_sequence_flows"] != ""
        and row["rustiflow_cic_flows"] != ""
    ]
    error_rows = [row for row in results if row["run_status"] == "ERROR"]

    comparisons = [
        (
            "DarkFlow sequence vs DarkFlow CIC",
            "darkflow_sequence_flows",
            "darkflow_cic_flows",
            "darkflow_internal_status",
        ),
        (
            "RustiFlow CIC vs DarkFlow CIC",
            "rustiflow_cic_flows",
            "darkflow_cic_flows",
            "rustiflow_vs_darkflow_cic_status",
        ),
        (
            "RustiFlow CIC vs DarkFlow sequence",
            "rustiflow_cic_flows",
            "darkflow_sequence_flows",
            "rustiflow_vs_sequence_status",
        ),
    ]
    pair_stats = {
        title: pair_summary(results, left_key, right_key, status_key)
        for title, left_key, right_key, status_key in comparisons
    }

    summary_lines = [
        "DarkFlow / RustiFlow Flow count comparison",
        f"PCAP root: {root}",
        f"DarkFlow binary: {darkflow_bin}",
        f"RustiFlow binary: {rustiflow_bin}",
        f"PCAP files found: {total}",
        f"PCAPs successful in all three runs: {len(successful_all)}",
        f"PCAPs with at least one failed run: {len(error_rows)}",
        "",
        "Shared settings:",
        f"  active_timeout={args.active_timeout}",
        f"  idle_timeout={args.idle_timeout}",
        f"  expiration_check_interval={args.expiration_check_interval}",
        f"  threads={args.threads if args.threads is not None else 'tool defaults'}",
        "  early_export=disabled",
        "",
        "Pairwise comparisons (totals use PCAPs where both sides succeeded):",
    ]
    for title, _, _, _ in comparisons:
        stats = pair_stats[title]
        summary_lines.extend(
            [
                f"  {title}:",
                f"    paired PCAPs: {stats['paired_pcaps']}",
                f"    same-count PCAPs: {stats['matches']}",
                f"    different-count PCAPs: {stats['different']}",
                f"    left total: {stats['left_total']}",
                f"    right total: {stats['right_total']}",
                f"    left - right: {stats['left_minus_right']}",
            ]
        )
    summary_lines.extend(
        [
            "",
            f"Detailed CSV: {report_csv}",
            f"Feature CSVs: {output_dir / 'darkflow_cic'}, "
            f"{output_dir / 'darkflow_sequence'}, {output_dir / 'rustiflow_cic'}",
            f"Logs: {output_dir / 'logs'}",
        ]
    )

    summary_path = output_dir / "summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n========== SUMMARY ==========")
    print(f"PCAP files found                 : {total}")
    print(f"Successful in all three runs    : {len(successful_all)}")
    print(f"PCAPs with failed run(s)        : {len(error_rows)}")
    for title, _, _, _ in comparisons:
        stats = pair_stats[title]
        print(
            f"{title}: paired={stats['paired_pcaps']}, "
            f"match={stats['matches']}, diff={stats['different']}, "
            f"total_delta={stats['left_minus_right']}"
        )
    print(f"Detailed report                 : {report_csv}")
    print(f"Summary                         : {summary_path}")

    diff_rows = [
        row
        for row in results
        if row["darkflow_internal_status"] == "DIFF"
        or row["rustiflow_vs_darkflow_cic_status"] == "DIFF"
        or row["rustiflow_vs_sequence_status"] == "DIFF"
    ]
    if diff_rows:
        print("\n[DIFF] First 20 PCAPs with at least one count mismatch:")
        for row in diff_rows[:20]:
            print(
                f"  {row['pcap']}: "
                f"DF_CIC={row['darkflow_cic_flows']}, "
                f"DF_SEQ={row['darkflow_sequence_flows']}, "
                f"RF_CIC={row['rustiflow_cic_flows']}"
            )

    if error_rows:
        print("\n[ERROR] Check the error and per-run log columns in the CSV.")

    # A count mismatch is an experimental result, not a script execution failure.
    return 1 if error_rows else 0


if __name__ == "__main__":
    sys.exit(main())
