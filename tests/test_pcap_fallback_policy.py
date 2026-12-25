import pytest

from hypertor.core import pcap_cache as pc


def test_darkflow_binding_unavailable_is_fallback_eligible():
    error = pc.DarkFlowUnavailableError(
        "DarkFlow flow-level ABI missing/incompatible; rebuild the binding"
    )
    assert pc._darkflow_fallback_reason(error) == str(error)


def test_arbitrary_runtime_error_is_not_fallback_eligible():
    assert pc._darkflow_fallback_reason(RuntimeError("corrupt packet record")) is None


def test_missing_darkflow_extension_raises_typed_fallback_error(monkeypatch):
    monkeypatch.setattr(pc, "_DARKFLOW_NATIVE", None, raising=False)

    def missing_extension(_name):
        raise ImportError("darkflow_native is not installed")

    monkeypatch.setattr(pc.importlib, "import_module", missing_extension)
    with pytest.raises(pc.DarkFlowUnavailableError, match="extension is required"):
        pc._load_darkflow_native()


def test_collect_raw_sources_retries_missing_packet_decoder_with_scapy(tmp_path, monkeypatch):
    import json
    import sqlite3
    import struct
    from pathlib import Path

    capture = tmp_path / "one.pcap"
    capture.write_bytes(
        struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1)
    )
    options = pc.PcapOptions(
        parser_backend="darkflow",
        flow_mode="legacy",
        fallback_backend="scapy",
    )
    records = [{"path": capture.name, **pc._stat(capture)}]
    calls = []

    def fake_raw_cache(_root, _source, cache_dir, requested):
        calls.append(requested)
        if requested.parser_backend == "darkflow":
            raise pc.DarkFlowUnavailableError("DarkFlow Python extension is required")
        assert requested.parser_backend == "scapy"
        assert requested.flow_mode == "legacy"
        db = Path(cache_dir) / "scapy-fallback.sqlite"
        db.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(db) as connection:
            connection.execute("CREATE TABLE capture_stats (json TEXT NOT NULL)")
            connection.execute(
                "INSERT INTO capture_stats VALUES (?)",
                (json.dumps({"flow_count": 1, "packet_count": 3}),),
            )
        return db

    monkeypatch.setattr(pc, "_raw_cache", fake_raw_cache)
    sources, skipped = pc._collect_raw_sources(
        tmp_path, records, tmp_path / "raw", options
    )

    assert not skipped
    assert len(calls) == 2
    assert sources[0][0]["_effective_parser_backend"] == "scapy"
    assert sources[0][0]["_effective_flow_mode"] == "legacy"
    assert "extension is required" in sources[0][0]["_fallback_reason"]


def test_default_pcap_backend_uses_darkflow_with_scapy_fallback():
    options = pc.PcapOptions()
    assert options.parser_backend == "darkflow"
    assert options.fallback_backend == "scapy"


def test_netmambaplus_sequence_source_records_darkflow_scapy_fallback():
    import ast
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    source = (
        project_root / "data/exps/NetMambaPlus/prepare_netmambaplus_tor.py"
    ).read_text()
    tree = ast.parse(source)
    node = next(
        item
        for item in tree.body
        if isinstance(item, ast.FunctionDef)
        and item.name == "sequence_source_from_manifest"
    )
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<sequence-source>", "exec"), namespace)
    choose = namespace["sequence_source_from_manifest"]

    native = [{"flow_mode": "darkflow", "parser_backend": "darkflow", "fallback_reason": None}]
    fallback = [{"flow_mode": "legacy", "parser_backend": "scapy", "fallback_reason": "missing binding"}]
    mixed = native + fallback
    assert choose("darkflow", native) == "darkflow_native_flow"
    assert choose("darkflow", fallback) == "scapy_legacy_fallback"
    assert choose("darkflow", mixed) == "darkflow_native_flow_with_scapy_fallback"


def test_missing_native_flow_binding_does_not_downgrade_dataset(tmp_path, monkeypatch):
    path = tmp_path / "a.pcap"
    path.write_bytes(b"test")
    calls = []
    def fail(root, source, cache, options):
        calls.append(options.parser_backend)
        raise pc.DarkFlowUnavailableError("rebuild the binding")
    monkeypatch.setattr(pc, "_raw_cache", fail)
    with pytest.raises(pc.DarkFlowUnavailableError, match="rebuild the binding"):
        pc._collect_raw_sources(tmp_path, [{"path": path.name, **pc._stat(path)}],
                                tmp_path / "cache", pc.PcapOptions(flow_mode="darkflow"))
    assert calls == ["darkflow"]
