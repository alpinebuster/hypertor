"""Clean, fixed, class-stratified data for native full-data baseline training.

The adapters already reproduce the native input encodings. Store those exact
arrays without converting padded/clipped sequences back to pseudo raw values.
"""
from pathlib import Path
import json
import numpy as np

from hypertor.core.baseline_validation import validation_indices


def split_rows(labels, global_labels, fraction, seed):
    """Inner split on original capture/ordinal order, identical to episodic splits."""
    fit, valid = [], []
    for label in global_labels:
        rows = np.flatnonzero(labels == label)
        fi, vi = validation_indices(len(rows), label, fraction, seed, 1, fit_required=1)
        fit.extend(rows[fi])
        valid.extend(rows[vi])
    return np.asarray(fit, dtype=np.int64), np.asarray(valid, dtype=np.int64)


def export_native_splits(output, outer, test, labels, fraction, seed, representation):
    """Export all and only selected original flows; no views and no test adaptation."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    labels = sorted(int(c) for c in labels)
    keys = ("bytes", "sizes", "intervals") if representation == "multimodal" else ("bytes",)
    fields = (*keys, "labels", "ids")
    for pool in (outer, test):
        if not set(fields) <= set(pool):
            raise ValueError("Missing native data fields")
        if any(len(pool[k]) != len(pool["labels"]) for k in fields):
            raise ValueError("Native features and IDs are not aligned")
        if len(set(pool["ids"].tolist())) != len(pool["ids"]):
            raise ValueError("Duplicate original Flow ID")
        if set(np.unique(pool["labels"])) != set(labels):
            raise ValueError("Selected classes are absent or unexpected")
    if set(outer["ids"]) & set(test["ids"]):
        raise ValueError("Train/Test Flow overlap")
    fit, val = split_rows(outer["labels"], labels, fraction, seed)
    manifest = {"protocol": "full_supervised", "global_labels": labels,
                "representation": representation, "val_fraction_of_outer_train": fraction,
                "split_seed": seed, "pools": {}}
    for split, pool, indices in (("train", outer, fit), ("valid", outer, val),
                                 ("test", test, np.arange(len(test["labels"])))):
        y_global = pool["labels"][indices]
        y = np.searchsorted(labels, y_global).astype(np.int64)
        ids = np.asarray(pool["ids"][indices], dtype=str)
        np.savez_compressed(output / f"data-{split}.npz", labels=y, flow_ids=ids,
                            global_labels=np.asarray(labels, dtype=np.int64),
                            **{k: pool[k][indices] for k in keys})
        manifest["pools"][split] = {"count": len(indices), "class_counts": {
            str(c): int(np.sum(y_global == c)) for c in labels}, "flow_ids": ids.tolist()}
    (output / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("[SUPERVISED SPLIT] " + json.dumps({s: {k: v for k,v in p.items() if k != "flow_ids"}
                                               for s,p in manifest["pools"].items()}))
    return manifest


def native_tensor_dataset(path, multimodal=False, seq_len=None):
    """The upstream trainers' exact normalized input layout, from clean NPZ."""
    import torch
    from torch.utils.data import TensorDataset
    with np.load(path, allow_pickle=False) as z:
        b = z["bytes"]
        y = z["labels"]
        labels = z["global_labels"]
        if b.dtype != np.uint8 or b.shape != (len(y), 1600):
            raise ValueError(f"Invalid native byte array: {b.shape}/{b.dtype}")
        if y.dtype != np.int64 or not np.array_equal(np.unique(y), np.arange(len(labels))):
            raise ValueError("Native class mapping must be contiguous and complete")
        x = torch.from_numpy(b).float().div_(127.5).sub_(1)
        target = torch.from_numpy(y)
        if multimodal:
            s, t = z["sizes"], z["intervals"]
            if s.shape != (len(y), seq_len) or t.shape != s.shape or not np.isfinite(s).all() or not np.isfinite(t).all():
                raise ValueError("Invalid paired sequence arrays")
            ds = TensorDataset(x.reshape(-1, 1, 1, 1600), torch.from_numpy(s).float(),
                               torch.from_numpy(t).float(), target)
        else:
            ds = TensorDataset(x.reshape(-1, 1, 40, 40), target)
        ds.idx2label = {i: str(c) for i, c in enumerate(labels.tolist())}
        ds.classes = [str(c) for c in labels.tolist()]
        ds.targets = y.tolist()
    return ds
