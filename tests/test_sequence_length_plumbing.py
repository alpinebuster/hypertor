"""Regression tests for the shared 16..1024 packet-sequence contract."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hypertor.sequence_config import resolve_sequence_length
from hypertor.aug.tcp.netmambaplus import native_sequence

ROOT = Path(__file__).resolve().parents[1]


def test_hypertor_sequence_length_resolution_and_legacy_aliases():
    assert resolve_sequence_length(64, ["3", "32"], 32) == 64
    assert resolve_sequence_length(None, ["3", "128"], 32) == 128
    assert resolve_sequence_length(None, ["3", "32"], 256) == 256
    assert resolve_sequence_length(None, ["3", "64"], 64) == 64


def test_hypertor_sequence_length_rejects_out_of_range_and_conflicting_legacy_values():
    for value in (0, 15, 1025):
        with pytest.raises(ValueError, match="seqlen"):
            resolve_sequence_length(value, [3, 32], 32)
    with pytest.raises(ValueError, match="Conflicting"):
        resolve_sequence_length(None, [3, 64], 128)
    with pytest.raises(ValueError, match="conflicts"):
        resolve_sequence_length(64, [3, 128], 32)


@pytest.mark.parametrize("seq_len", [16, 32, 256, 512, 1024])
def test_netmambaplus_native_sequence_emits_requested_length(seq_len):
    lengths = np.arange(1, seq_len + 1, dtype=np.float64)
    iat = np.linspace(0.0, 1.0, seq_len, dtype=np.float64)
    sizes, intervals = native_sequence(lengths, iat, "sizes", seq_len=seq_len)
    assert sizes.shape == intervals.shape == (seq_len,)
    assert np.isfinite(sizes).all() and np.isfinite(intervals).all()


def load_netmambaplus_adapter():
    path = ROOT / "data/exps/NetMambaPlus/netmambaplus_tor.py"
    spec = importlib.util.spec_from_file_location("netmambaplus_tor_seqtest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_netmambaplus_checkpoint_position_embedding_resize_preserves_byte_tokens():
    adapter = load_netmambaplus_adapter()
    source_len, target_len, byte_patches, dim = 20, 128, 7, 8
    source = torch.arange(1 * (2 * source_len + byte_patches + 3) * dim, dtype=torch.float32)
    source = source.reshape(1, 2 * source_len + byte_patches + 3, dim)
    resized = adapter.resize_fuse3_pos_embed(source, target_len, byte_patches)
    assert resized.shape == (1, 2 * target_len + byte_patches + 3, dim)
    # The two CLS embeddings and byte branch are learned for the unchanged byte
    # encoder and must not be interpolated when only size/IAT sequence length moves.
    torch.testing.assert_close(resized[:, target_len : target_len + 1], source[:, source_len : source_len + 1])
    torch.testing.assert_close(
        resized[:, 2 * target_len + 1 : 2 * target_len + 2],
        source[:, 2 * source_len + 1 : 2 * source_len + 2],
    )
    torch.testing.assert_close(resized[:, 2 * target_len + 2 :], source[:, 2 * source_len + 2 :])


def test_netmambaplus_vendored_finetune_pos_embed_resize_matches_model_layout():
    path = ROOT / "data/exps/NetMambaPlus/src/util/pos_embed.py"
    spec = importlib.util.spec_from_file_location("netmambaplus_pos_embed_seqtest", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    source_len, target_len, byte_patches, dim = 20, 64, 11, 12
    source = torch.randn(1, 2 * source_len + byte_patches + 3, dim)
    model = SimpleNamespace(
        num_size_patches=target_len,
        num_iat_patches=target_len,
        num_byte_patches=byte_patches,
        pos_embed=torch.empty(1, 2 * target_len + byte_patches + 3, dim),
    )
    checkpoint = {"pos_embed": source.clone()}
    module.interpolate_pos_embed(model, checkpoint)
    assert checkpoint["pos_embed"].shape == model.pos_embed.shape
    torch.testing.assert_close(
        checkpoint["pos_embed"][:, 2 * target_len + 2 :],
        source[:, 2 * source_len + 2 :],
    )


def test_hypertor_cli_sequence_length_auto_expands_raw_packet_cache():
    import subprocess
    import sys

    code = (
        "from absl import flags; "
        "from hypertor import common_flags, aug_flags, pcap_flags; "
        "import hypertor.train as train; "
        "F=flags.FLAGS; F(['test','--seqlen=1024']); "
        "print(pcap_flags.options()['packet_limit']); "
        "print(__import__('hypertor.aug.tcp.tor', fromlist=['']).make_tcp_augmentation_config().target_seq_len); "
        "print(train._common_model_config()['flows_shape'])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)},
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.splitlines() == ["1024", "1024", "(3, 1024)"]


def test_hypertor_cli_rejects_packet_limit_shorter_than_seqlen():
    import subprocess
    import sys

    code = (
        "from absl import flags; "
        "from hypertor import common_flags, aug_flags, pcap_flags; "
        "F=flags.FLAGS; F(['test','--seqlen=512','--pcap_packet_limit=256']); "
        "pcap_flags.options()"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)},
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "smaller than seqlen" in result.stderr


def test_netmambaplus_upstream_run_scripts_read_shared_seqlen_environment(monkeypatch):
    import importlib.util

    monkeypatch.setenv("SEQLEN", "512")
    for filename in ("run_pt.py", "run_ft.py", "run_ft_lda.py"):
        path = ROOT / "data/exps/NetMambaPlus/src/scripts" / filename
        spec = importlib.util.spec_from_file_location(f"seq_{filename.replace('.', '_')}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert module.SEQ_PACKET_NUM == 512
