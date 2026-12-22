import numpy as np
import pytest

from hypertor.core.flow_episodes import sample_disjoint_flow_episode


def test_support_query_are_disjoint_by_original_flow_even_with_augmented_views():
    # Two rows per source flow model an original sample plus one TCP-Aug view.
    groups = np.asarray([f"flow-{i}" for i in range(12) for _ in range(2)])
    data = {
        label: np.arange(len(groups), dtype=np.float32).reshape(-1, 1, 1, 1)
        for label in (0, 1)
    }
    group_ids = {label: groups.copy() for label in data}

    np.random.seed(7)
    xs, ys, xq, yq = sample_disjoint_flow_episode(
        data, [0, 1], n_way=2, k_shot=4, q_query=5, group_ids=group_ids
    )

    assert xs.shape == (8, 1, 1, 1)
    assert xq.shape == (10, 1, 1, 1)
    assert torch_counts(ys, 2, 4)
    assert torch_counts(yq, 2, 5)

    for label, samples in ((0, data[0]), (1, data[1])):
        # Sample values are row indices; recover their source Flow group.
        support_rows = xs[ys == (0 if label == 0 else 1), 0, 0, 0].numpy().astype(int)
        query_rows = xq[yq == (0 if label == 0 else 1), 0, 0, 0].numpy().astype(int)
        support_groups = set(groups[support_rows])
        query_groups = set(groups[query_rows])
        assert len(support_groups) == 4
        assert len(query_groups) == 5
        assert support_groups.isdisjoint(query_groups)


def torch_counts(labels, n_way, expected):
    import torch

    return torch.equal(
        torch.bincount(labels, minlength=n_way),
        torch.full((n_way,), expected, dtype=torch.long),
    )


def test_disjoint_sampler_fails_instead_of_reusing_support_flows():
    data = {0: np.zeros((20, 1, 1, 1), dtype=np.float32)}
    groups = {0: np.asarray([f"flow-{i // 2}" for i in range(20)])}
    with pytest.raises(ValueError, match="independent source Flows"):
        sample_disjoint_flow_episode(data, [0], 1, 8, 3, groups)


def test_many_cached_views_do_not_overweight_augmented_variant():
    # Each source has one clean row and 50 cached augmented views.
    n_groups, views_per_group = 10, 51
    groups = np.asarray(
        [f"flow-{i}" for i in range(n_groups) for _ in range(views_per_group)]
    )
    data = {0: np.arange(len(groups), dtype=np.float32).reshape(-1, 1, 1, 1)}
    np.random.seed(19)
    augmented = 0
    total = 0
    for _ in range(100):
        xs, _ys, xq, _yq = sample_disjoint_flow_episode(data, [0], 1, 5, 5, {0: groups})
        rows = np.concatenate([xs[:, 0, 0, 0], xq[:, 0, 0, 0]]).astype(int)
        augmented += int(np.count_nonzero(rows % views_per_group != 0))
        total += len(rows)
    assert 0.4 < augmented / total < 0.6


def test_classwise_kq_produces_ragged_but_disjoint_episode():
    import torch

    data = {
        label: np.arange(12, dtype=np.float32).reshape(-1, 1, 1, 1) + label * 100
        for label in (0, 1)
    }
    groups = {
        label: np.asarray([f"{label}-flow-{i}" for i in range(12)]) for label in data
    }
    np.random.seed(23)
    xs, ys, xq, yq = sample_disjoint_flow_episode(
        data,
        [0, 1],
        n_way=2,
        k_shot={0: 4, 1: 2},
        q_query={0: 5, 1: 3},
        group_ids=groups,
    )
    assert xs.shape[0] == 6
    assert xq.shape[0] == 8
    assert sorted(torch.bincount(ys, minlength=2).tolist()) == [2, 4]
    assert sorted(torch.bincount(yq, minlength=2).tolist()) == [3, 5]
    for local in (0, 1):
        support = xs[ys == local, 0, 0, 0].numpy()
        query = xq[yq == local, 0, 0, 0].numpy()
        support_ids = {str(int(value % 100)) for value in support}
        query_ids = {str(int(value % 100)) for value in query}
        assert support_ids.isdisjoint(query_ids)


def test_native_task_generator_draws_classwise_support_query_without_replacement():
    from hypertor.core.common_ht import DatasetConfig
    from hypertor.core.datasets import TaskGenerator

    config = DatasetConfig(
        dataset_name="sc",
        use_label_subset=[0, 1],
        balanced_batches=True,
        pcap_train_fraction=0.8,
        pcap_support_per_class={0: 4, 1: 2},
        pcap_query_per_class={0: 5, 1: 3},
    )
    data = {
        label: np.arange(20, dtype=np.float32).reshape(-1, 1, 1) + label * 100
        for label in (0, 1)
    }
    generator = TaskGenerator(config, data, num_labels=2, always_same_labels=True)
    np.random.seed(29)
    support, query = generator._make_semisupervised_samples(
        [config.pcap_support_per_class, config.pcap_query_per_class], [0, 0]
    )
    support_samples, support_labels, support_classes = support
    query_samples, query_labels, query_classes = query
    assert [len(x) for x in support_samples] == [4, 2]
    assert [len(x) for x in query_samples] == [5, 3]
    for label in (0, 1):
        support_values = set(support_samples[label][:, 0, 0].astype(int))
        query_values = set(query_samples[label][:, 0, 0].astype(int))
        assert support_values.isdisjoint(query_values)
        assert len(support_values) == config.pcap_support_per_class[label]
        assert len(query_values) == config.pcap_query_per_class[label]
