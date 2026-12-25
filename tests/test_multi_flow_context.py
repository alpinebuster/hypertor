import pytest

from hypertor.core.multi_flow_context import evaluation_provider


def test_test_provider_rejects_unlabeled_auxiliary_pool():
    with pytest.raises(ValueError, match="Test-time unlabeled auxiliary flows are disabled"):
        evaluation_provider(None, None, None, "/tmp/test-auxiliary-pcaps", "")


def test_test_provider_rejects_test_auxiliary_label_map():
    with pytest.raises(ValueError, match="Test-time unlabeled auxiliary flows are disabled"):
        evaluation_provider(None, None, None, "", "test-label-map.json")


@pytest.mark.parametrize("legacy", [False, True])
def test_auxiliary_episode_budget_and_clean_test_provider(monkeypatch, legacy):
    import numpy as np
    import torch
    from hypertor.core import common_ht, multi_flow_context

    n, k = 7, 5
    u = 21 if legacy else 3
    cfg = common_ht.DatasetConfig(
        dataset_name="sc", balanced_batches=True, pcap_path="mock",
        num_unlabeled_per_class=3 if legacy else 0,
        num_unlabeled_per_episode=0 if legacy else 3,
        smooth_probability=0, negate_probability=0,
    )
    model = common_ht.LayerwiseModelConfig(
        num_labels=n, num_transformer_samples=n*k+u,
        num_cnn_samples=n, flows_shape=(3, 32), generator="joint",
        shared_head_weight=0,
    )
    def fake_dataset(arr, model_cfg, data_cfg):
        assert model_cfg.num_transformer_samples == n*k
        assert data_cfg.auxiliary_count(n) == 0
        labels = torch.arange(n).repeat_interleave(k)
        return common_ht.DatasetSamples(
            transformer_samples=torch.zeros(n*k, 1, 3, 32),
            transformer_labels=labels,
            transformer_real_classes=labels.clone(),
            cnn_samples=torch.zeros(n, 1, 3, 32),
            cnn_labels=torch.arange(n), cnn_real_classes=torch.arange(n),
        )
    monkeypatch.setattr(multi_flow_context.train_lib, "make_dataset", fake_dataset)
    monkeypatch.setattr(multi_flow_context, "load_context", lambda *a, **kw: np.zeros((100, 1, 3, 32)))
    train, val = multi_flow_context.build_batch_providers(
        {}, model, cfg, test_dataset_config=cfg, test_numpy_arr={},
        enabled=True, train_path="mock", validation_fraction=0.1,
    )
    for batch in (train(), val()):
        assert len(batch.transformer_labels) == n*k+u
        assert (batch.transformer_labels == n).sum().item() == u
        assert len(batch.cnn_labels) == n
    test = multi_flow_context.evaluation_provider({}, model, cfg, "")()
    assert len(test.transformer_labels) == n*k
    assert (test.transformer_labels == n).sum().item() == 0
