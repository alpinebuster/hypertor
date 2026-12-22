"""Clean, flow-disjoint validation and train-view handling for episodic baselines."""

import argparse
import copy
import random

import numpy as np
import torch


def build_training_views(pc, selected, augmentation, clean_config, simulator):
    """Keep the original row first, and append at most one simulated view per Flow.

    The shared HyperTor builder intentionally replaces clean rows. Episodic
    baselines instead need both views; their sampler weights source IDs equally.
    Do not change the main HyperTor cache contract.
    """
    clean, provenance, counts = pc._build_arrays(selected, clean_config, simulator)
    if not any(
        getattr(augmentation, flag)
        for flag in (
            "simulate_nagle",
            "simulate_packet_shift",
            "simulate_packet_loss",
            "simulate_packet_duplication",
        )
    ):
        return clean, provenance, counts
    augmented, aug_provenance, aug_counts = pc._build_arrays(
        selected, augmentation, simulator
    )
    for label in clean:
        key = f"base_id_{label}"
        if not np.array_equal(provenance[key], aug_provenance[key]):
            raise RuntimeError("Clean and simulated Flow IDs differ")
        mask = aug_provenance[f"seed_{label}"] >= 0
        clean[label] = np.concatenate((clean[label], augmented[label][mask]))
        for prefix in ("base_id", "source", "seed", "protocol"):
            name = f"{prefix}_{label}"
            provenance[name] = np.concatenate(
                (provenance[name], aug_provenance[name][mask])
            )
        counts[str(label)] = dict(aug_counts[str(label)], total_rows=len(clean[label]))
    return clean, provenance, counts


def partition_training(data, groups, labels, fraction, seed, required):
    """Split only the outer Train pool. Validation and diagnostics use clean rows.

    All variants of a source remain together; no validation Flow is optimized on.
    The first cached row for each ID is guaranteed clean by build_training_views.
    """
    if not 0 <= fraction < 1:
        raise ValueError("--val-fraction must be in [0, 1)")
    fit, fit_groups, clean_fit, clean_groups, val, val_groups = ({} for _ in range(6))
    for label in labels:
        ids = np.asarray(groups[label]).astype(str)
        unique, first = np.unique(ids, return_index=True)
        count = len(unique)
        class_required = _class_value(required, label)
        if fraction:
            _, chosen = validation_indices(count, label, fraction, seed, class_required)
        else:
            chosen = np.empty(0, dtype=int)
        mask = np.ones(count, dtype=bool)
        mask[chosen] = False
        fit_rows = np.isin(ids, unique[mask])
        fit[label], fit_groups[label] = data[label][fit_rows], ids[fit_rows]
        clean_fit[label], clean_groups[label] = data[label][first[mask]], unique[mask]
        val[label], val_groups[label] = data[label][first[~mask]], unique[~mask]
    return fit, fit_groups, clean_fit, clean_groups, val, val_groups


def add_validation_flags(parser):
    parser.add_argument(
        "--adaptive-query",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Adapt K and Q independently per class to each class's disjoint "
            "Fit/Validation/Test capacity; reduce Q before reducing K."
        ),
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.25,
        help="Fraction of outer Train reserved for clean validation; 0 disables.",
    )
    parser.add_argument("--val-every", type=int, default=250)
    parser.add_argument("--val-episodes", type=int, default=64)
    parser.add_argument(
        "--val-patience",
        type=int,
        default=8,
        help="Stop after this many validations without improvement.",
    )


def validation_config(args):
    from hypertor.core.episode_capacity import query_metadata

    config = {
        key: getattr(args, key)
        for key in (
            "val_fraction",
            "val_every",
            "val_episodes",
            "val_patience",
            "seed",
            "eval_seed",
            "k_shot",
            "q_query",
            "n_way",
        )
    }
    if getattr(args, "adaptive_query", False):
        config.update(query_metadata(args))
    return config


def diagnostic_evaluate(evaluate, model, episodes, args, device, seed):
    """Use eval protocol without perturbing the optimization RNG or model mode."""
    py_state, np_state = random.getstate(), np.random.get_state()
    modes = [(module, module.training) for module in model.modules()]
    opts = copy.copy(args)
    opts.warmup, opts.eval_episodes, opts.eval_seed = 0, args.val_episodes, seed
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            return evaluate(model, episodes, opts, device)["accuracy_pct"]
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        for module, mode in modes:
            module.training = mode


class ValidationSelector:
    def __init__(self, args, evaluate, episodes, device):
        if min(args.val_every, args.val_episodes, args.val_patience) < 1:
            raise ValueError(
                "Validation intervals, episodes and patience must be positive"
            )
        self.args, self.evaluate, self.episodes, self.device = (
            args,
            evaluate,
            episodes,
            device,
        )
        self.best_score, self.best_step, self.bad = -float("inf"), None, 0
        self.best_state, self.history = None, []
        self.peak = 0.0

    def check(self, model, step):
        if step != 1 and step % self.args.val_every and step != self.args.train_steps:
            return False
        if self.device.type == "cuda":
            self.peak = max(
                self.peak, torch.cuda.max_memory_allocated(self.device) / 1e9
            )
        score = diagnostic_evaluate(
            self.evaluate,
            model,
            self.episodes,
            self.args,
            self.device,
            self.args.eval_seed + 1,
        )
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite validation accuracy")
        self.history.append({"step": step, "accuracy_pct": score})
        print(f"validation step={step} clean_query_acc={score:.2f}%", flush=True)
        if score > self.best_score:
            self.best_score, self.best_step, self.bad = score, step, 0
            self.best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            self.bad += 1
        if self.device.type == "cuda":
            # evaluate resets peak counters; restart training accounting here.
            torch.cuda.reset_peak_memory_stats(self.device)
        return self.bad >= self.args.val_patience

    def restore(self, model):
        if self.best_state is None:
            raise RuntimeError("No validation checkpoint was recorded")
        model.load_state_dict(self.best_state)
        print(
            f"best validation step={self.best_step} acc={self.best_score:.2f}%",
            flush=True,
        )

    def metadata(self):
        return dict(
            best_step=self.best_step,
            best_validation_accuracy_pct=self.best_score,
            validation_history=self.history,
        )


def _class_value(value, label):
    if isinstance(value, dict):
        if label in value:
            return int(value[label])
        if str(label) in value:
            return int(value[str(label)])
        raise KeyError(f"No validation capacity requirement for class {label}")
    return int(value)


def validation_indices(count, label, fraction, seed, required, fit_required=None):
    """Deterministic partition of already outer-Train rows, never Test.

    ``required`` and ``fit_required`` may be scalar counts or class-keyed maps.
    """
    if not 0 <= fraction < 1:
        raise ValueError("--val-fraction must be in [0,1)")
    required = _class_value(required, label)
    fit_required = (
        required if fit_required is None else _class_value(fit_required, label)
    )
    if not fraction:
        return np.arange(count), np.empty(0, dtype=int)
    if count < required + fit_required:
        raise ValueError(
            f"class {label}: {count} Train flows; fit and validation need "
            f"{fit_required} and {required} flows respectively. "
            "Reduce this class's K/Q, collect more eligible original flows, "
            "or choose a feasible split; never duplicate flows across partitions."
        )
    nval = min(count - fit_required, max(required, round(count * fraction)))
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(label), 7919]))
    chosen = rng.choice(count, nval, replace=False)
    mask = np.ones(count, dtype=bool)
    mask[chosen] = False
    return np.flatnonzero(mask), np.sort(chosen)


def select_adaptation_steps(args, score, candidates=None):
    """Choose an adaptation budget only on independent validation episodes."""
    if candidates is None:
        candidates = sorted(
            {max(1, args.ft_steps // 4), max(1, args.ft_steps // 2), args.ft_steps}
        )
    scores = [
        {"steps": int(step), "accuracy_pct": float(score(step))} for step in candidates
    ]
    if not all(np.isfinite(row["accuracy_pct"]) for row in scores):
        raise FloatingPointError("Non-finite validation accuracy")
    best = max(scores, key=lambda row: (row["accuracy_pct"], -row["steps"]))
    return {
        "selected_ft_steps": best["steps"],
        "validation_accuracy_pct": best["accuracy_pct"],
        "candidates": scores,
    }
