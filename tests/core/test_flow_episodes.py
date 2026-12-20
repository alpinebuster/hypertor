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
