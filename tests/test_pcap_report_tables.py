"""Regression tests for three-stage class-wise TeX reports (no PCAP needed)."""

import json
import subprocess
import sys
from pathlib import Path

from hypertor.core import pcap_cache as pc


def _report(dataset, browsing, chat):
    stages = ("original", "eligible", "retained")
    counts = {i: (0, 0, 0) for i in range(len(pc.CLASS_NAMES))}
    counts.update({0: browsing, 1: chat})
    return {
        "dataset": dataset,
        "cache_role": "labeled",
        **{
            stage + "_flows": sum(c[j] for c in counts.values())
            for j, stage in enumerate(stages)
        },
        "class_statistics": {
            str(i): dict(zip(stages, values)) for i, values in counts.items()
        },
        "class_distribution": {str(i): values[2] for i, values in counts.items()},
    }


def _table(tex, label):
    return tex.split(r"\label{" + label + "}", 1)[1].split(r"\end{table*}", 1)[0]


def test_report_three_class_stages(tmp_path):
    output = tmp_path / "report.tex"
    reports = {
        "cicdarknet": _report("cicdarknet", (1000, 200, 50), (40, 30, 10)),
        "safesurf2025": _report("safesurf2025", (8, 4, 2), (2, 1, 1)),
    }
    pc.write_dataset_tables(reports, output)
    tex = output.read_text()
    assert tex.count(r"\begin{table*}") == 4
    for suffix, browsing, chat, total in (
        (
            "_original",
            "1,000 & -- & 8 & --",
            "40 & -- & 2 & --",
            "1,040 & -- & 10 & --",
        ),
        ("_eligible", "200 & -- & 4 & --", "30 & -- & 1 & --", "230 & -- & 5 & --"),
        ("", "50 & -- & 2 & --", "10 & -- & 1 & --", "60 & -- & 3 & --"),
    ):
        table = _table(tex, "tab:class_distribution" + suffix)
        assert "Browsing & " + browsing + r" \\" in table
        assert "Chat & " + chat + r" \\" in table
        assert "Total & " + total + r" \\" in table
        assert r"P2P & 0 & -- & 0 & -- \\" in table


def test_older_report_does_not_invent_counts(tmp_path):
    output = tmp_path / "report.tex"
    report = _report("tcub", (10, 4, 2), (5, 3, 1))
    del report["class_statistics"]
    pc.write_dataset_tables({"tcub": report}, output)
    tex = output.read_text()
    for suffix in ("_original", "_eligible"):
        assert r"Browsing & -- & -- & -- & -- \\" in _table(
            tex, "tab:class_distribution" + suffix
        )
    assert r"Browsing & -- & 2 & -- & -- \\" in _table(tex, "tab:class_distribution")


def test_report_cli_from_existing_json(tmp_path):
    source = tmp_path / "existing.stats.json"
    output = tmp_path / "new.tex"
    source.write_text(json.dumps(_report("tcub", (9, 6, 3), (0, 0, 0))))
    subprocess.run(
        [
            sys.executable,
            str(Path(pc.__file__).resolve()),
            "--report",
            str(source),
            "--tex_output",
            str(output),
        ],
        check=True,
    )
    assert r"Browsing & -- & 9 & -- & -- \\" in _table(
        output.read_text(), "tab:class_distribution_original"
    )
    assert r"Browsing & -- & 6 & -- & -- \\" in _table(
        output.read_text(), "tab:class_distribution_eligible"
    )
