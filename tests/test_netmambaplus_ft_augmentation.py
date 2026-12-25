"""CPU regression tests for temporary NetMamba+ support-only augmentation."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hypertor.aug.tcp.netmambaplus import native_sequence, support_views


def adapter():
    path = Path(__file__).resolve().parents[1] / "data/exps/NetMambaPlus/netmambaplus_tor.py"
    spec = importlib.util.spec_from_file_location("netmambaplus_tor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture():
    raw = np.zeros((4, 15, 20), dtype=np.float64)
    raw[:, 0] = np.where((np.arange(20) // 3) % 2 == 0, 1, -1)
    raw[:, 1] = 100
    raw[:, 2] = np.arange(20)  # adjacent ACK+payload segments within RTT window
    raw[:, 8] = 1
    headers = np.full((4, 20), 40, dtype=np.uint8)
    encoded = [native_sequence(r[0] * r[1], np.diff(r[2], prepend=r[2, 0]) / 1e6, "signed_sizes") for r in raw]
    return dict(raw_sequence=raw, tcp_headers=headers,
                bytes=np.repeat(np.arange(4, dtype=np.uint8)[:, None], 1600, axis=1),
                sizes=np.stack([e[0] for e in encoded]), intervals=np.stack([e[1] for e in encoded]),
                protocols=np.array([6, 17, 6, 17], dtype=np.uint8),
                meta={"size_key": "signed_sizes"})


def test_actual_simulator_preserves_clean_rows_and_udp(monkeypatch):
    monkeypatch.setattr("random.random", lambda: 0.5)
    data = fixture()
    before = {k: v.copy() for k, v in data.items() if isinstance(v, np.ndarray)}
    args = SimpleNamespace(nagle=True, shift=False, loss=False, ft_aug_variants=2)
    sizes, times = support_views(data["raw_sequence"], data["tcp_headers"],
        data["protocols"] == 6, data["sizes"], data["intervals"], "signed_sizes", args)
    assert sizes.shape == times.shape == (4, 2, 20)
    assert np.any(sizes[0] != data["sizes"][0])
    np.testing.assert_array_equal(sizes[1], np.repeat(data["sizes"][1:2], 2, axis=0))
    np.testing.assert_array_equal(times[1], np.repeat(data["intervals"][1:2], 2, axis=0))
    for k, v in before.items():
        np.testing.assert_array_equal(data[k], v)


@pytest.mark.parametrize("enabled", [False, True])
def test_ft_only_sequence_changes_query_and_support_metrics_are_clean(monkeypatch, enabled):
    mod = adapter()
    data = fixture()
    dev = torch.device("cpu")
    support = mod.tensors(data, np.array([0, 1]), [0, 1], dev, include_aug=enabled)
    query = mod.tensors(data, np.array([2, 3]), [0, 1], dev)
    assert query[4] is None
    # Deterministic stand-in views; the actual simulator is tested separately.
    def views(raw, headers, tcp, sizes, times, key, args):
        assert raw.shape[0] == 2 and tcp.tolist() == [True, False]
        return np.repeat((sizes + 100)[:, None], 2, axis=1), np.repeat((times + .1)[:, None], 2, axis=1)
    monkeypatch.setattr(mod, "support_views", views)
    seen = []
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(3, 2)
        def forward(self, b, s, t):
            seen.append((self.training, b.detach().clone(), s.detach().clone(), t.detach().clone()))
            return {"logits": self.head(torch.stack([b.mean((1, 2, 3)), s.mean(1)/3000, t.mean(1)], 1))}
    model = Model()
    initial = {k: v.clone() for k, v in model.state_dict().items()}
    args = SimpleNamespace(tcp_aug=enabled, ft_aug_variants=2, aug_probability=1., ft_lr=.001,
        ft_batch_size=2, ft_steps=2, smoothing=0., query_batch_size=0)
    result = mod.run_episode(model, lambda: [{"params": model.parameters()}], initial, support, query, args, dev)
    assert result["support_augmented_count"] == int(enabled)
    for training, b, s, t in seen[:2]:
        assert training
        for i in range(len(b)):
            original = next(j for j in range(2) if torch.equal(b[i], support[0][j]))
            delta = 100 if enabled and original == 0 else 0
            torch.testing.assert_close(s[i], support[1][original] + delta)
            torch.testing.assert_close(t[i], support[2][original] + (.1 if delta else 0))
    for row, original in zip(seen[2:], [query, support]):
        assert not row[0]
        for got, expected in zip(row[1:], original[:3]):
            torch.testing.assert_close(got, expected)
