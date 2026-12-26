from __future__ import annotations

from types import SimpleNamespace

from hypertor import train
from hypertor.core.common_ht import DatasetConfig, LayerwiseModelConfig


def test_adaptive_pcap_plan_does_not_require_global_balanced_batches(monkeypatch):
    monkeypatch.setattr(
        train,
        "FLAGS",
        SimpleNamespace(
            samples_cnn=4,
            eval_batch_size=4,
            pcap_val_fraction=0.1,
        ),
    )
    train_cfg = DatasetConfig(
        dataset_name="sc",
        use_label_subset=[0, 1],
        balanced_batches=False,
        pcap_train_fraction=0.8,
    )
    test_cfg = DatasetConfig(
        dataset_name="sc",
        use_label_subset=[0, 1],
        balanced_batches=False,
        pcap_train_fraction=0.8,
    )
    model_cfg = LayerwiseModelConfig(
        num_labels=2,
        num_transformer_samples=4,
        num_cnn_samples=4,
        flows_shape=(3, 8),
    )

    plan = train.make_pcap_episode_plan(
        {0: 100, 1: 100}, model_cfg, train_cfg, test_cfg
    )

    assert plan["k_shot_by_class"] == {"0": 2, "1": 2}
    assert plan["q_query_by_class"] == {"0": 2, "1": 2}
