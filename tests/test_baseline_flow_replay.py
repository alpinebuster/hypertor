"""Raw cache / native replay agreement without CUDA or model dependencies."""

import argparse
import ast
import logging
import os
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hypertor.core import pcap_cache as pc
from hypertor.core.episode_capacity import rebalance_split_counts
from hypertor.core.baseline_validation import add_validation_flags
from test_cic_flow_partition import pkt


class NativePacket:
    def __init__(self, record, index):
        self.time = Decimal(record.time_ns) / 10**9
        self.index = index

    def __len__(self):
        return 100 + self.index


def build(tmp_path, monkeypatch, options):
    source = tmp_path / "chat.pcap"
    source.write_bytes(b"synthetic decoded input")
    database = tmp_path / "raw.sqlite3"
    # Termination flags, mixed protocols, reverse direction, expiry buckets,
    # out-of-order timestamps and a flow exceeding the stored prefix cap.
    records = [
        pkt(0, flags=2),
        pkt(1, reverse=True, flags=1),
        pkt(2, reverse=True, protocol=17, flags=0),
        pkt(3, flags=4),
        pkt(4, flags=2, seq=20),
        pkt(245, reverse=True),
        pkt(246),
        pkt(720),
        pkt(721),
        pkt(719),
        pkt(722, version=6),
    ]

    def decode(path, capture=None, *, with_native=False, **kwargs):
        for index, record in enumerate(records):
            if capture is not None:
                capture["packet_count"] += 1
            yield (record, NativePacket(record, index)) if with_native else record

    monkeypatch.setattr(pc, "_iter_packet_records", decode)
    identity = pc._raw_cache_identity(
        source.parent, {"path": source.name, **pc._stat(source)}, options
    )
    pc._extract_to_sqlite(source, database, options, identity)
    return source, database, records


@pytest.mark.parametrize("include_udp", [True, False])
def test_shared_native_replay(tmp_path, monkeypatch, include_udp):
    options = pc.PcapOptions(parser_backend="scapy", include_udp=include_udp, packet_limit=3)
    source, db, records = build(tmp_path, monkeypatch, options)
    with pc._read_db(db) as conn:
        rows = conn.execute(
            "SELECT id,packet_count,protocol FROM flow_stats ORDER BY id"
        ).fetchall()
    wanted = {row[0] for row in rows}
    assert rows[0] == (0, 3, 6)

    def encode(flow, raw, first_five, lengths, times):
        assert len(first_five) == min(5, flow.full_n)
        assert len(lengths) == raw.shape[1] == min(options.packet_limit, flow.full_n)
        assert lengths == [len(p) for p in first_five[: len(lengths)]]
        assert times == [p.time for p in first_five[: len(times)]]
        return ([p.index for p in first_five], flow.protocol)

    result = pc._replay_selected_flows(source, db, wanted, encode)
    assert set(result) == wanted
    for fid, n, protocol in rows:
        assert len(result[fid][0]) == min(n, 5)
        assert result[fid][1] == protocol
    assert result[0] == ([0, 1, 3], 6)
    assert pc._replay_selected_flows(source, db, {0}, encode) == {0: result[0]}


def test_replay_fails_on_wrong_stats(tmp_path, monkeypatch):
    source, db, _ = build(tmp_path, monkeypatch, pc.PcapOptions(parser_backend="scapy", include_udp=True))
    import sqlite3

    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE flow_stats SET protocol=17 WHERE id=0")
    with pytest.raises(RuntimeError, match="disagrees"):
        pc._replay_selected_flows(source, db, {0}, lambda *args: None)


def test_replay_rejects_old_raw_cache_version(tmp_path, monkeypatch):
    import json
    import sqlite3

    source, db, _ = build(tmp_path, monkeypatch, pc.PcapOptions(parser_backend="scapy"))
    with sqlite3.connect(db) as conn:
        identity = json.loads(conn.execute("SELECT json FROM meta").fetchone()[0])
        identity["raw_cache_version"] = pc.RAW_CACHE_VERSION - 1
        conn.execute("UPDATE meta SET json=?", (json.dumps(identity),))
    with pytest.raises(RuntimeError, match="Outdated raw cache"):
        pc._replay_selected_flows(source, db, {0}, lambda *args: None)


def test_raw_cache_build_emits_live_progress(tmp_path, monkeypatch, caplog):
    source = tmp_path / "chat.pcap"
    source.write_bytes(b"synthetic decoded input")
    database = tmp_path / "raw.sqlite3"
    packets = [pkt(0), pkt(1, reverse=True), pkt(2)]

    def decode(path, capture=None, *, progress_callback=None, **kwargs):
        for index, record in enumerate(packets, start=1):
            if capture is not None:
                capture["packet_count"] += 1
                capture["first_ns"] = (
                    record.time_ns
                    if capture["first_ns"] is None
                    else min(capture["first_ns"], record.time_ns)
                )
                capture["last_ns"] = (
                    record.time_ns
                    if capture["last_ns"] is None
                    else max(capture["last_ns"], record.time_ns)
                )
            if progress_callback is not None:
                progress_callback(index)
            yield record

    monkeypatch.setattr(pc, "_iter_packet_records", decode)
    options = pc.PcapOptions(parser_backend="scapy")
    identity = pc._raw_cache_identity(
        source.parent, {"path": source.name, **pc._stat(source)}, options
    )
    with caplog.at_level(logging.INFO, logger="hypertor.core.pcap_cache"):
        pc._extract_to_sqlite(
            source, database, options, identity, progress_interval=0.0
        )

    assert "[RAW BUILD START] chat.pcap" in caplog.text
    assert "[RAW BUILD PROGRESS] chat.pcap" in caplog.text
    assert "[RAW BUILD DONE] chat.pcap" in caplog.text


ADAPTERS = [
    "LEXNet/lexnet_tor.py",
    "MAML/maml_tor.py",
    "MetaRockETC/metarocketc_tor.py",
    "ProtoNet/protonet_tor.py",
    "NetMamba/netmamba_byte_tor.py",
    "NetMambaPlus/prepare_netmambaplus_tor.py",
]


def load_functions(relative, names, **namespace):
    """Exercise real adapter functions without importing optional model packages."""
    path = Path(__file__).resolve().parents[1] / "data/exps" / relative
    tree = ast.parse(path.read_text())
    nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    scope = {
        "__file__": str(path),
        "__doc__": "",
        "argparse": argparse,
        "Path": Path,
        "np": np,
        "os": os,
        "OFFICIAL_SHA": "dummy",
        "rebalance_split_counts": rebalance_split_counts,
        "add_validation_flags": add_validation_flags,
        **namespace,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


@pytest.mark.parametrize("relative", ADAPTERS)
def test_adapter_backend_flags(relative):
    # NetMambaPlus defines its parser inside main; execute the parser prefix only.
    if relative.startswith("NetMambaPlus"):
        path = Path(__file__).resolve().parents[1] / "data/exps" / relative
        tree = ast.parse(path.read_text())
        main = next(
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
        )
        main.body = main.body[
            : next(
                i
                for i, n in enumerate(main.body)
                if isinstance(n, ast.Assign)
                and isinstance(n.value, ast.Call)
                and isinstance(n.value.func, ast.Attribute)
                and n.value.func.attr == "parse_args"
            )
        ]
        main.body.append(ast.parse("return p").body[0])
        scope = {
            "__file__": str(path),
            "__doc__": "",
            "argparse": argparse,
            "Path": Path,
        }
        exec(
            compile(
                ast.fix_missing_locations(ast.Module(body=[main], type_ignores=[])),
                str(path),
                "exec",
            ),
            scope,
        )
        parser = scope["main"]()
    else:
        parser = load_functions(relative, {"parser"})["parser"]()
    required = []
    for action in parser._actions:
        if action.required:
            required.extend(
                [
                    action.option_strings[0],
                    action.choices[0] if action.choices else "dummy",
                ]
            )
    defaults = parser.parse_args(required)
    byte_only = relative.startswith("NetMamba/")
    if byte_only:
        assert not hasattr(defaults, "pcap_backend")
    else:
        assert defaults.pcap_backend == "darkflow"
    assert (defaults.idle_timeout, defaults.active_timeout) == (30.0, 120)
    if hasattr(defaults, "val_patience"):
        assert defaults.val_patience == (0 if relative.startswith("LEXNet/") else 20)
    assert defaults.include_udp is False and defaults.deduplicate is True
    if relative.startswith(("MAML/", "ProtoNet/", "MetaRockETC/")):
        assert defaults.simulation_views_per_flow == 2
    explicit = parser.parse_args(required + ([] if byte_only else ["--pcap-backend", "scapy"]) + ["--idle-timeout", "120", "--no-include-udp", "--deduplicate"])
    assert (explicit.idle_timeout, explicit.include_udp, explicit.deduplicate) == (120, False, True)
    if not byte_only:
        assert explicit.pcap_backend == "scapy"
    with pytest.raises(SystemExit):
        parser.parse_args(required + ["--pcap-flow-mode", "legacy"])


@pytest.mark.parametrize("relative", [
    "supervised/lexnet_supervised.py",
    "supervised/prepare_netmamba_supervised.py",
    "supervised/prepare_netmambaplus_supervised.py",
])
def test_supervised_timeout_and_patience_defaults(relative, monkeypatch):
    import sys
    parse_args = load_functions(relative, {"parse_args"})["parse_args"]
    required = ["--hypertor-root", "dummy", "--data-pcap-dir", "dummy",
                "--cache-dir", "dummy", "--output-dir", "dummy", "--dataset", "sc"]
    model = relative.split("/")[1].split("_")[1] if "prepare_" in relative else "lexnet"
    required += [f"--{model}-root", "dummy", f"--{model}-adapter-root", "dummy"]
    monkeypatch.setattr(sys, "argv", [relative, *required])
    defaults = parse_args()
    assert (defaults.idle_timeout, defaults.active_timeout) == (30.0, 120)
    assert defaults.include_udp is False and defaults.deduplicate is True
    if model == "lexnet":
        assert defaults.val_patience == 0
        assert defaults.val_every == 1
    monkeypatch.setattr(sys, "argv", [relative, *required, "--idle-timeout", "5"])
    assert parse_args().idle_timeout == 5


def test_both_byte_adapters_use_same_ids(tmp_path, monkeypatch):
    source, db, _ = build(
        tmp_path, monkeypatch, pc.PcapOptions(parser_backend="scapy", packet_limit=3, include_udp=True)
    )
    args = SimpleNamespace(min_flow_packets=1)
    byte = load_functions(
        ADAPTERS[4],
        {"_extract_selected_hypertor_bytes", "packet_prefix_to_array"},
        BYTE_PACKET_NUM=5,
        BYTE_LEN=1600,
        HEX_CHARS_PER_PACKET=640,
        BYTE_ENCODING={"packets_per_flow": 5, "byte_length": 1600},
        _native_packet_part=lambda p: f"{p.index:02x}" * 320,
    )
    plus = load_functions(
        ADAPTERS[5], {"replay_test_flows"}, BYTE_PACKET_NUM=10,
        BYTE_LEN=1600, BYTE_ENCODING={"packets_per_flow": 10, "byte_length": 1600},
    )
    netmamba = byte["_extract_selected_hypertor_bytes"](source, db, {0}, args, pc)[0]
    b, raw, proto = plus["replay_test_flows"](
        source,
        db,
        {0},
        args,
        pc,
        lambda p: byte["packet_prefix_to_array"]([f"{x.index:02x}" * 320 for x in p]),
    )[0]
    np.testing.assert_array_equal(b, netmamba)
    np.testing.assert_array_equal(raw[1], [60, 60, 60])
    np.testing.assert_array_equal(raw[0], [1, -1, 1])
    np.testing.assert_array_equal(pc.packet_iat_us(pc._sequence_for_view(raw)[2]) / 1e6, [0, 1, 2])
    assert proto == 6


@pytest.mark.parametrize("relative", ADAPTERS[1:])
def test_adapter_split_moves_only_minimum_train_shortfall_to_test(relative):
    scope = load_functions(relative, {"split_flow_references"})
    selected = {
        1: [("chat.sqlite3", i, object()) for i in range(45)],
        3: [("ftp.sqlite3", i, object()) for i in range(100)],
    }
    train, test, stats = scope["split_flow_references"](
        selected, 0.8, 2026, min_test_flows=11
    )
    assert {k: len(v) for k, v in train.items()} == {1: 34, 3: 80}
    assert {k: len(v) for k, v in test.items()} == {1: 11, 3: 20}
    assert stats["1"]["moved_train_to_test"] == 2
    assert stats["3"]["moved_train_to_test"] == 0
    for label in selected:
        train_ids = {row[1] for row in train[label]}
        test_ids = {row[1] for row in test[label]}
        assert train_ids.isdisjoint(test_ids)
        assert train_ids | test_ids == {row[1] for row in selected[label]}


def test_lexnet_split_indices_rebalances_without_touching_other_classes():
    scope = load_functions("LEXNet/lexnet_tor.py", {"_flow_split_indices"})
    train, test = scope["_flow_split_indices"](45, 1, 0.8, 2026, 11)
    assert (len(train), len(test)) == (34, 11)
    assert set(train).isdisjoint(set(test))


def test_hypertor_pcap_split_rebalances_only_the_test_shortfall():
    selected = {
        1: [("chat.sqlite3", i, object()) for i in range(45)],
        3: [("ftp.sqlite3", i, object()) for i in range(100)],
    }
    train, test, details = pc.split_flow_references(
        selected, 0.8, 2026, min_test_flows=11
    )
    assert {label: len(refs) for label, refs in train.items()} == {1: 34, 3: 80}
    assert {label: len(refs) for label, refs in test.items()} == {1: 11, 3: 20}
    assert details["1"]["moved_train_to_test"] == 2
    assert details["3"]["moved_train_to_test"] == 0
    for label in selected:
        train_ids = {ref[1] for ref in train[label]}
        test_ids = {ref[1] for ref in test[label]}
        assert train_ids.isdisjoint(test_ids)
        assert train_ids | test_ids == {ref[1] for ref in selected[label]}


def test_netmamba_standalone_scapy_never_uses_rust(tmp_path, monkeypatch):
    import tempfile
    records = [pkt(i) for i in range(6)]
    def decode(path, capture, *, include_udp, with_native, progress_callback):
        for i, record in enumerate(records):
            pc._update_capture_stats(capture, record.time_ns)
            yield (record, NativePacket(record, i)) if with_native else record
    monkeypatch.setattr(pc, "_iter_scapy_packet_records", decode)
    monkeypatch.setattr(pc, "_load_darkflow_native", lambda: pytest.fail("Rust packet API"))
    byte = load_functions(ADAPTERS[4], {"capture_arrays", "packet_prefix_to_array"},
                          pc=pc, tempfile=tempfile, logging=logging, BYTE_PACKET_NUM=5,
                          BYTE_LEN=1600, HEX_CHARS_PER_PACKET=640,
                          BYTE_ENCODING={"packets_per_flow": 5, "byte_length": 1600},
                          _native_packet_part=lambda p: f"{p.index:02x}" * 320)
    source = tmp_path / "dummy.pcap"
    source.write_bytes(b"dummy")
    actual = list(byte["capture_arrays"](source))
    assert len(actual) == 1
    np.testing.assert_array_equal(actual[0], np.repeat(np.arange(5, dtype=np.uint8), 320))


def test_netmamba_cold_and_warm_cache_without_binding(tmp_path, monkeypatch):
    import dataclasses, hashlib, json, tempfile, zipfile
    from collections import defaultdict
    from hypertor.core.episode_capacity import required_test_flows
    root = tmp_path / "captures"
    root.mkdir()
    source = root / "chat.pcap"
    source.write_bytes(b"test capture")
    upstream = tmp_path / "upstream"
    (upstream / "dataset").mkdir(parents=True)
    (upstream / "dataset/dataset_common.py").write_text("# test encoder")
    records = [pkt(i, port=10000 + flow) for flow in range(4) for i in range(5)]
    calls = []
    def decode(path, capture, *, include_udp, with_native, progress_callback):
        calls.append(with_native)
        for i, record in enumerate(records):
            pc._update_capture_stats(capture, record.time_ns)
            if progress_callback:
                progress_callback(i + 1)
            yield (record, NativePacket(record, i)) if with_native else record
    monkeypatch.setattr(pc, "_iter_scapy_packet_records", decode)
    monkeypatch.setattr(pc, "_load_darkflow_native", lambda: pytest.fail("Rust packet API"))
    monkeypatch.setattr(pc, "_load_darkflow_flow_native", lambda: pytest.fail("Rust flow API"))
    byte = load_functions(ADAPTERS[4], {"prepare_data", "sha256", "split_flow_references",
        "_flow_reference_manifest", "_read_byte_split_cache", "_save_byte_split_cache",
        "_extract_selected_hypertor_bytes", "packet_prefix_to_array"},
        pc=pc, logging=logging, dataclasses=dataclasses, hashlib=hashlib, json=json,
        tempfile=tempfile, zipfile=zipfile, defaultdict=defaultdict, required_test_flows=required_test_flows,
        BYTE_PACKET_NUM=5, BYTE_LEN=1600,
        HEX_CHARS_PER_PACKET=640,
        BYTE_ENCODING={"packets_per_flow": 5, "byte_length": 1600},
        CLASSES=pc.CLASS_NAMES, _native_packet_part=lambda p: f"{p.index:02x}" * 320)
    args = SimpleNamespace(data_pcap_dir=str(root), input_kind="capture", label_map="", recursive=True,
        packet_limit=256, idle_timeout=240, skip_unknown_labels=False, deduplicate=True, fingerprint="stat",
        pcap_sampling_seed=2026, include_udp=True, pcap_backend="scapy",
        cache_dir=str(tmp_path / "cache"), dataset="sc", samples_per_label=0, min_flow_packets=5,
        k_shot=1, q_query=1, adaptive_query=True, train_fraction=0.5, split_seed=2026, rebuild_cache=False)
    train, test, key, info = byte["prepare_data"](args, upstream)
    assert calls == [False, True]
    assert info["pcap_backend"] == "scapy" and info["pcap_flow_mode"] == "darkflow"
    assert train[1].shape == test[1].shape == (2, 1600)
    assert train[1].dtype == test[1].dtype == np.uint8
    raw_db, = (tmp_path / "cache/pcap/sc/raw").glob("*.sqlite3")
    with pc._read_db(raw_db) as db:
        options = json.loads(db.execute("SELECT json FROM meta").fetchone()[0])["parser_options"]
        assert options["parser_backend"] == "scapy" and options["flow_mode"] == "darkflow"
    # The same backend must reuse its cache.
    train2, test2, key2, _ = byte["prepare_data"](args, upstream)
    assert key2 == key and calls == [False, True]
    np.testing.assert_array_equal(train[1], train2[1])
    np.testing.assert_array_equal(test[1], test2[1])


def test_netmambaplus_uses_native_sequence_not_frame_measurements(monkeypatch):
    raw = np.zeros((15, 4), dtype=np.float64)
    raw[0] = [1, -1, 1, -1]
    raw[1] = [40, 60, 80, 100]
    raw[2] = [0, 10, -5, 20]
    original = raw.copy()
    prefix = [object() for _ in range(4)]
    encoded = np.arange(1600, dtype=np.uint16).astype(np.uint8)
    def replay(path, database, wanted, callback):
        assert wanted == {7}
        return {7: callback(SimpleNamespace(identity=7, protocol=6), raw, prefix,
                            [54, 74, 94, 114], [1.0, 2.0, 3.0, 4.0])}
    def encode(packets):
        assert packets is prefix
        return encoded
    monkeypatch.setattr(pc, "_replay_selected_flows", replay)
    plus = load_functions(ADAPTERS[5], {"replay_test_flows"})
    result = plus["replay_test_flows"]("capture", "db", {7},
        SimpleNamespace(min_flow_packets=1, pcap_backend="darkflow"), pc, encode)[7]
    b, sequence, proto = result
    assert b is encoded and proto == 6
    np.testing.assert_array_equal(raw, original)
    np.testing.assert_array_equal(sequence, original)
    chronological = pc._sequence_for_view(sequence)
    np.testing.assert_array_equal(chronological[1], [80, 40, 60, 100])
    np.testing.assert_array_equal(chronological[2], [0, 5, 15, 25])
    np.testing.assert_allclose(pc.packet_iat_us(chronological[2]) / 1e6, [0, 5e-6, 1e-5, 1e-5])
