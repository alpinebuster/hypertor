import json

import pytest

from hypertor.core import pcap_cache as pc


def test_only_darkflow_backend_is_supported():
    options = pc.PcapOptions()
    assert options.parser_backend == "darkflow"
    pc._validate_pcap_options(options)

    with pytest.raises(ValueError, match="native DarkFlow"):
        pc._validate_pcap_options(
            pc.dataclasses.replace(options, parser_backend="scapy")
        )


def test_collect_raw_sources_skips_bad_capture_without_fallback(tmp_path, monkeypatch):
    good = tmp_path / "good.pcap"
    bad = tmp_path / "bad.pcap"
    good.write_bytes(b"good")
    bad.write_bytes(b"bad")
    records = [
        {"path": path.name, **pc._stat(path)}
        for path in (good, bad)
    ]
    calls = []

    def fake_raw_cache(_root, source, cache_dir, requested):
        calls.append((source["path"], requested.parser_backend))
        if source["path"] == "bad.pcap":
            raise pc.PcapReadError("unsupported PCAP linktype 147")
        return cache_dir / "good.sqlite"

    monkeypatch.setattr(pc, "_raw_cache", fake_raw_cache)
    ready, skipped = pc._collect_raw_sources(
        tmp_path, records, tmp_path / "cache", pc.PcapOptions()
    )

    assert calls == [("good.pcap", "darkflow"), ("bad.pcap", "darkflow")]
    assert len(ready) == 1
    assert ready[0][0]["_effective_parser_backend"] == "darkflow"
    assert ready[0][0]["_effective_flow_mode"] == "darkflow"
    assert len(skipped) == 1
    assert skipped[0]["path"] == "bad.pcap"

    report = pc._pcap_error_report_path(
        tmp_path, tmp_path / "cache", pc.PcapOptions()
    )
    payload = json.loads(report.read_text())
    assert payload["skipped_count"] == 1
    assert "fallback_count" not in payload
    assert "fallback_pcaps" not in payload


def test_native_incomplete_record_error_is_a_skippable_bad_capture(tmp_path):
    path = tmp_path / "truncated.pcap"

    def read(*_args, **_kwargs):
        raise RuntimeError("incomplete record at offset 34402261")

    with pytest.raises(pc.PcapReadError, match="incomplete record at offset 34402261"):
        pc._read_native_capture(path, read)


def test_sequence_manifest_accepts_only_native_darkflow():
    native = [{
        "flow_mode": "darkflow",
        "parser_backend": "darkflow",
    }]
    assert pc.sequence_source_from_manifest("darkflow", native) == "darkflow_native_flow"

    with pytest.raises(ValueError, match="Only native DarkFlow"):
        pc.sequence_source_from_manifest("scapy", native)

    with pytest.raises(ValueError, match="Invalid DarkFlow-only"):
        pc.sequence_source_from_manifest(
            "darkflow",
            [{"flow_mode": "cicflowmeter", "parser_backend": "darkflow"}],
        )


def test_missing_native_flow_binding_does_not_downgrade_dataset(tmp_path, monkeypatch):
    path = tmp_path / "a.pcap"
    path.write_bytes(b"test")
    calls = []

    def fail(root, source, cache, options):
        calls.append(options.parser_backend)
        raise pc.DarkFlowUnavailableError("rebuild the binding")

    monkeypatch.setattr(pc, "_raw_cache", fail)
    with pytest.raises(pc.DarkFlowUnavailableError, match="rebuild the binding"):
        pc._collect_raw_sources(
            tmp_path,
            [{"path": path.name, **pc._stat(path)}],
            tmp_path / "cache",
            pc.PcapOptions(),
        )
    assert calls == ["darkflow"]
