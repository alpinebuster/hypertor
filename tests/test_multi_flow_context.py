import pytest

from hypertor.core.multi_flow_context import evaluation_provider


def test_test_provider_rejects_unlabeled_auxiliary_pool():
    with pytest.raises(ValueError, match="Test-time unlabeled auxiliary flows are disabled"):
        evaluation_provider(None, None, None, "/tmp/test-auxiliary-pcaps", "")


def test_test_provider_rejects_test_auxiliary_label_map():
    with pytest.raises(ValueError, match="Test-time unlabeled auxiliary flows are disabled"):
        evaluation_provider(None, None, None, "", "test-label-map.json")
