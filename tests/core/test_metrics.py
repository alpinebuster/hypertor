import torch

from hypertor.core.metrics import (
    class_balanced_accuracy,
    class_balanced_cross_entropy,
)


def test_class_balanced_accuracy_does_not_overweight_large_query_class():
    # Class 0 has ten queries and is perfect; class 1 has two and is entirely wrong.
    labels = torch.tensor([0] * 10 + [1] * 2)
    predictions = torch.tensor([0] * 10 + [0] * 2)
    score = class_balanced_accuracy(predictions, labels)
    torch.testing.assert_close(score, torch.tensor(0.5))


def test_class_balanced_cross_entropy_averages_per_class():
    logits = torch.tensor(
        [[4.0, 0.0]] * 10 + [[4.0, 0.0]] * 2,
        dtype=torch.float32,
    )
    labels = torch.tensor([0] * 10 + [1] * 2)
    per_class = torch.stack(
        [
            torch.nn.functional.cross_entropy(logits[labels == c], labels[labels == c])
            for c in (0, 1)
        ]
    ).mean()
    torch.testing.assert_close(class_balanced_cross_entropy(logits, labels), per_class)
