"""Load classifiers on demand so ProtoNet does not import unrelated vision models."""

from importlib import import_module

_METHODS = {
    "BDCSPN": "bd_cspn",
    "FEAT": "feat",
    "FewShotClassifier": "few_shot_classifier",
    "Finetune": "finetune",
    "LaplacianShot": "laplacian_shot",
    "MatchingNetworks": "matching_networks",
    "PrototypicalNetworks": "prototypical_networks",
    "PTMAP": "pt_map",
    "RelationNetworks": "relation_networks",
    "SimpleShot": "simple_shot",
    "TIM": "tim",
    "TransductiveFinetuning": "transductive_finetuning",
}
__all__ = list(_METHODS)


def __getattr__(name):
    if name not in _METHODS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_METHODS[name]}", __name__), name)
    globals()[name] = value
    return value
