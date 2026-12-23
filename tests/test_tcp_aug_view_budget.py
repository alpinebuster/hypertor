"""Equal per-source TCP augmentation-view budgets across supported adapters."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hypertor.aug.tcp.tor import TCPAugmentationConfig
from hypertor.core import baseline_validation, pcap_cache as pc
from hypertor.core.common_ht import DatasetConfig
from hypertor.core.datasets import TaskGenerator


def test_baseline_builder_keeps_clean_and_two_views_per_tcp_source():
    calls = []

    class FakePC:
        @staticmethod
        def _build_arrays(selected, augmentation, simulator, *, view_index=0):
            calls.append(view_index if augmentation.simulate_nagle else "clean")
            base_ids = np.asarray(["flow-0", "flow-1", "flow-2"])
            base = np.asarray([10, 20, 30], dtype=np.float32).reshape(3, 1, 1, 1)
            if augmentation.simulate_nagle:
                values = [100 + 100 * view_index, 20, 300 + 100 * view_index]
                seeds = [2026, -1, 2026]
                augmented = 2
            else:
                values = [10, 20, 30]
                seeds = [-1, -1, -1]
                augmented = 0
            arrays = {
                1: np.asarray(values, dtype=np.float32).reshape(3, 1, 1, 1)
            }
            provenance = {
                "base_id_1": base_ids,
                "source_1": np.asarray(["a", "b", "c"]),
                "seed_1": np.asarray(seeds, dtype=np.int64),
                "protocol_1": np.asarray([6, 17, 6], dtype=np.uint8),
            }
            counts = {
                "1": {
                    "base": len(base),
                    "augmented": augmented,
                    "unique_augmented_sources": augmented,
                    "total_rows": len(base),
                }
            }
            return arrays, provenance, counts

    selected = {1: [(Path("capture.pcap"), i, None) for i in range(3)]}
    clean_config = TCPAugmentationConfig(target_seq_len=1, drop_seq_len=1)
    aug_config = TCPAugmentationConfig(
        simulate_nagle=True,
        target_seq_len=1,
        drop_seq_len=1,
        simulation_samples_perclass=0,
    )

    arrays, provenance, counts = baseline_validation.build_training_views(
        FakePC,
        selected,
        aug_config,
        clean_config,
        simulator=object,
        views_per_flow=2,
    )

    np.testing.assert_array_equal(
        arrays[1][:, 0, 0, 0], [10, 20, 30, 100, 300, 200, 400]
    )
    np.testing.assert_array_equal(
        provenance["base_id_1"],
        ["flow-0", "flow-1", "flow-2", "flow-0", "flow-2", "flow-0", "flow-2"],
    )
    np.testing.assert_array_equal(
        provenance["protocol_1"], [6, 17, 6, 6, 6, 6, 6]
    )
    assert calls == ["clean", 0, 1]
    assert counts["1"]["augmented"] == 2
    assert counts["1"]["unique_augmented_sources"] == 2
    assert counts["1"]["augmented_views"] == 4
    assert counts["1"]["views_per_source"] == 2
    assert counts["1"]["total_rows"] == 7


def test_baseline_builder_rejects_invalid_view_budget():
    with pytest.raises(ValueError, match="views_per_flow"):
        baseline_validation.build_training_views(
            pc,
            {},
            TCPAugmentationConfig(),
            TCPAugmentationConfig(),
            simulator=object,
            views_per_flow=0,
        )


def test_pcap_view_index_changes_rng_not_source_selection(monkeypatch, tmp_path):
    def load_sequence(_db, identity):
        return np.full((len(pc.FEATURE_NAMES), 4), identity + 1, dtype=np.float32), 6

    class RandomViewSimulator:
        def __init__(self, _config):
            pass

        @staticmethod
        def augment_tcp_sequence(sequence):
            return sequence + np.random.random(sequence.shape).astype(np.float32)

    monkeypatch.setattr(pc, "_load_sequence_and_protocol", load_sequence)
    monkeypatch.setattr(pc, "_normalize_features", lambda x: np.asarray(x, np.float32))
    selected = {
        1: [(tmp_path / "capture.pcap", i, "capture") for i in range(5)]
    }
    config = TCPAugmentationConfig(
        simulate_packet_loss=True,
        target_seq_len=4,
        drop_seq_len=1,
        simulation_samples_perclass=3,
        simulation_seeds=(2026, 2026),
    )

    view0, provenance0, counts0 = pc._build_arrays(
        selected, config, RandomViewSimulator, view_index=0
    )
    view1, provenance1, counts1 = pc._build_arrays(
        selected, config, RandomViewSimulator, view_index=1
    )
    view1_repeat, _, _ = pc._build_arrays(
        selected, config, RandomViewSimulator, view_index=1
    )

    np.testing.assert_array_equal(
        provenance0["base_id_1"], provenance1["base_id_1"]
    )
    np.testing.assert_array_equal(
        provenance0["seed_1"] >= 0, provenance1["seed_1"] >= 0
    )
    assert counts0["1"]["augmented"] == counts1["1"]["augmented"] == 3
    assert not np.array_equal(view0[1], view1[1])
    np.testing.assert_array_equal(view1[1], view1_repeat[1])


def test_hypertor_sampler_uses_clean_or_one_of_two_augmented_views():
    clean = np.zeros((1, 1, 1, 1), dtype=np.float32)
    data = {0: np.ones((1, 1, 1, 1), dtype=np.float32)}
    bank = np.asarray([1.0, 2.0], dtype=np.float32).reshape(1, 2, 1, 1, 1)
    config = DatasetConfig(
        dataset_name="synthetic",
        clean_views={0: clean},
        augmented_views={0: bank},
    )
    generator = TaskGenerator(config, data, num_labels=1, always_same_labels=True)

    np.random.seed(2026)
    rows = generator._sample_views(0, np.zeros(12000, dtype=np.int64))
    counts = np.bincount(rows[:, 0, 0, 0].astype(np.int64), minlength=3)
    proportions = counts / counts.sum()

    assert 0.47 < proportions[0] < 0.53
    assert 0.22 < proportions[1] < 0.28
    assert 0.22 < proportions[2] < 0.28
