"""Plan capacity-aware, per-class disjoint few-shot episodes."""

from __future__ import annotations


def required_test_flows(k_shot, q_query, adaptive_query=False, *, adaptive_k=False):
    """Minimum outer-Test flows needed before the classwise plan is known.

    Adaptive mode preserves the requested outer Train/Test ratio and lets the
    classwise planner fit K/Q to the resulting disjoint pools. Fixed mode still
    reserves K+Q Test flows and fails clearly when that cannot be satisfied.
    """
    k, q = int(k_shot), int(q_query)
    if k < 1 or q < 1:
        raise ValueError("k_shot and q_query must be positive")
    if adaptive_query or adaptive_k:
        # Every disjoint Test episode still needs at least one Support and Query.
        return 2
    return k + q


def rebalance_split_counts(total, fraction, min_test_flows=0, *, label=None):
    """Return (train, test, moved) after the smallest Train-to-Test move."""
    total = int(total)
    minimum = int(min_test_flows or 0)
    if total < 2 or not 0 < fraction < 1:
        raise ValueError("Need at least two original flows and a valid Train fraction")
    if minimum < 0:
        raise ValueError("min_test_flows must be nonnegative")

    requested_train = min(max(int(total * fraction), 1), total - 1)
    requested_test = total - requested_train
    actual_test = max(requested_test, minimum)
    actual_train = total - actual_test
    moved = actual_test - requested_test
    if actual_train < 1:
        prefix = f"class {label}: " if label is not None else ""
        raise ValueError(
            f"{prefix}{total} eligible original flows cannot provide at least "
            f"{minimum} Test flows while retaining a nonempty Train pool; "
            f"the requested split was Train={requested_train}/Test={requested_test}."
        )
    return actual_train, actual_test, moved


def split_counts(total, fraction, min_test_flows=0):
    train, test, _ = rebalance_split_counts(total, fraction, min_test_flows)
    return train, test


def validation_counts(count, fraction):
    """Round the nominal inner split once; never enlarge it to fit episodes."""
    if not 0 <= fraction < 1:
        raise ValueError("Validation fraction must be in [0, 1)")
    if not fraction:
        return int(count), 0
    if count < 2:
        raise ValueError("At least two original Train flows are needed for a validation split")
    nval = min(count - 1, max(1, round(count * fraction)))
    return count - nval, nval


def _classwise_plan(
    train_counts, test_counts, k, q, train_fraction, val_fraction, fit_required=None
):
    """Choose the largest feasible K first, then the largest feasible Q per class."""
    if not train_counts and not test_counts:
        raise ValueError("Training and testing need at least one selected class")

    per_class = {}
    for raw_label in sorted(set(train_counts) | set(test_counts), key=int):
        label = int(raw_label)
        limits = []
        if raw_label in train_counts:
            count = int(train_counts[raw_label])
            if val_fraction:
                fit, validation = validation_counts(count, val_fraction)
                capacity = min(fit, validation)
            else:
                capacity = count
            limits.append((capacity, "Fit/Validation" if val_fraction else "Fit"))
        if raw_label in test_counts:
            limits.append((int(test_counts[raw_label]), "Test"))
        capacity, phase = min(limits, key=lambda item: item[0])
        if capacity < 2:
            raise ValueError(
                f"class {label}: {phase} capacity={capacity} original flows/class; "
                "at least 2 distinct flows are required for one Support and one "
                "Query. This class cannot participate in a disjoint episode. "
                "No overlap or replacement is allowed."
            )
        effective_k = min(int(k), capacity - 1)
        effective_q = min(int(q), capacity - effective_k)
        per_class[str(label)] = {
            "capacity": int(capacity),
            "limiting_phase": phase,
            "requested_k_shot": int(k),
            "effective_k_shot": int(effective_k),
            "requested_q_query": int(q),
            "effective_q_query": int(effective_q),
        }

    k_by_class = {label: row["effective_k_shot"] for label, row in per_class.items()}
    q_by_class = {label: row["effective_q_query"] for label, row in per_class.items()}
    limiting_label = min(per_class, key=lambda label: per_class[label]["capacity"])
    limiting = per_class[limiting_label]
    return {
        "requested_k_shot": int(k),
        "requested_q_query": int(q),
        # Scalar effective values are minima for concise legacy summaries only.
        "effective_k_shot": min(k_by_class.values()),
        "effective_q_query": min(q_by_class.values()),
        "k_shot_by_class": k_by_class,
        "q_query_by_class": q_by_class,
        "per_class": per_class,
        "adaptive_k": True,
        "capacity_per_class": limiting["capacity"],
        "limiting_class": int(limiting_label),
        "limiting_phase": limiting["limiting_phase"],
        "train_fraction": float(train_fraction),
        "val_fraction": float(val_fraction),
        "outer_train_counts": {str(label): int(c) for label, c in train_counts.items()},
        "outer_test_counts": {str(label): int(c) for label, c in test_counts.items()},
    }


def plan_queries(
    population,
    train_labels,
    test_labels,
    k,
    q,
    train_fraction,
    val_fraction,
    min_test_flows=None,
    *,
    adapt_k=True,
    fit_required=None,
):
    """Plan per-class K/Q from eligible original-flow counts and outer splits."""
    if k < 1 or q < 1 or not 0 <= val_fraction < 1:
        raise ValueError("Require positive K/Q and validation fraction in [0, 1)")
    if not train_labels or not test_labels:
        raise ValueError("Training and testing each need at least one selected class")

    train_labels, test_labels = sorted(set(train_labels)), sorted(set(test_labels))
    train_counts, test_counts = {}, {}
    minimum = (2 if adapt_k else k + q) if min_test_flows is None else int(min_test_flows)
    for label in sorted(set(train_labels + test_labels)):
        total = int(population.get(label, 0))
        if total < 2:
            raise ValueError(
                f"class {label}: only {total} eligible original flows; cannot split"
            )
        nt, ne = split_counts(
            total,
            train_fraction,
            minimum if label in test_labels else 0,
        )
        if label in train_labels:
            train_counts[label] = nt
        if label in test_labels:
            test_counts[label] = ne

    if adapt_k:
        return _classwise_plan(
            train_counts, test_counts, k, q, train_fraction, val_fraction,
            fit_required=fit_required,
        )
    return plan_from_split_counts(
        train_counts, test_counts, k, q, train_fraction, val_fraction
    )


def plan_from_split_counts(
    train_counts,
    test_counts,
    k,
    q,
    train_fraction,
    val_fraction,
    *,
    adapt_k=False,
    fit_required=None,
):
    """Plan episodes from already-disjoint per-class Train/Test populations.

    Adaptive mode computes independent K_c/Q_c for every class. It preserves
    requested K first, reduces Q down to one, then reduces K only if necessary.
    Fixed mode retains the historical common-K adaptive-Q behavior.
    """
    if k < 1 or q < 1 or not 0 < train_fraction < 1 or not 0 <= val_fraction < 1:
        raise ValueError("Invalid K/Q or split fractions")
    if not train_counts or not test_counts:
        raise ValueError("Training and testing each need at least one selected class")
    if adapt_k:
        return _classwise_plan(
            train_counts, test_counts, k, q, train_fraction, val_fraction,
            fit_required=fit_required,
        )

    limits = [
        (int(c) // 2 if val_fraction else int(c), int(label),
         "Fit/Validation" if val_fraction else "Fit")
        for label, c in train_counts.items()
    ]
    limits += [(int(c), int(label), "Test") for label, c in test_counts.items()]
    capacity, label, phase = min(limits)
    effective = min(q, capacity - k)
    if effective < 1:
        raise ValueError(
            f"class {label}: {phase} capacity={capacity} original flows/class; "
            f"{k}-shot needs at least {k + 1} distinct flows. "
            "Collect more eligible flows, lower K explicitly, or choose a feasible "
            "Train/Validation/Test split. No overlap or replacement is allowed."
        )
    return {
        "k_shot": int(k),
        "requested_k_shot": int(k),
        "effective_k_shot": int(k),
        "requested_q_query": int(q),
        "effective_q_query": int(effective),
        "train_fraction": train_fraction,
        "val_fraction": val_fraction,
        "outer_train_counts": {str(label): int(c) for label, c in train_counts.items()},
        "outer_test_counts": {str(label): int(c) for label, c in test_counts.items()},
    }


def apply_adaptive_query(
    args, train_counts, test_counts, *, val_fraction, fit_required=None
):
    """Resolve per-class K/Q before sampling; preserve requested scalar flags."""
    if not getattr(args, "adaptive_query", False):
        args.k_shot_by_class = None
        args.q_query_by_class = None
        return
    import json

    previous = getattr(args, "episode_plan", None) or {}
    requested_k = previous.get(
        "requested_k_shot", getattr(args, "requested_k_shot", args.k_shot)
    )
    requested_q = previous.get(
        "requested_q_query", getattr(args, "requested_q_query", args.q_query)
    )
    args.episode_plan = plan_from_split_counts(
        train_counts,
        test_counts,
        requested_k,
        requested_q,
        args.train_fraction,
        val_fraction,
        adapt_k=True,
        fit_required=fit_required,
    )
    args.requested_k_shot = int(requested_k)
    args.requested_q_query = int(requested_q)
    args.k_shot_by_class = {
        int(label): int(value)
        for label, value in args.episode_plan["k_shot_by_class"].items()
    }
    args.q_query_by_class = {
        int(label): int(value)
        for label, value in args.episode_plan["q_query_by_class"].items()
    }
    print("[EPISODE PLAN] " + json.dumps(args.episode_plan, sort_keys=True), flush=True)


def query_metadata(args):
    plan = getattr(args, "episode_plan", None)
    return dict(
        requested_k_shot=plan["requested_k_shot"] if plan else args.k_shot,
        effective_k_shot=(
            plan["effective_k_shot"] if plan else args.k_shot
        ),
        requested_q_query=plan["requested_q_query"] if plan else args.q_query,
        effective_q_query=(
            plan["effective_q_query"] if plan else args.q_query
        ),
        k_shot_by_class=(plan.get("k_shot_by_class") if plan else None),
        q_query_by_class=(plan.get("q_query_by_class") if plan else None),
        episode_plan=plan,
    )


def count_for_class(values, label, default=None):
    """Read a scalar or class-keyed count mapping with integer/string keys."""
    if isinstance(values, dict):
        if label in values:
            return int(values[label])
        if str(label) in values:
            return int(values[str(label)])
        if default is not None:
            return int(default)
        raise KeyError(f"No episode count configured for class {label}")
    return int(values)


def verify_pool_counts(data, expected, phase):
    actual = {
        label: len(data[int(label)]) if int(label) in data else 0 for label in expected
    }
    if actual != expected:
        raise ValueError(
            f"{phase} original-flow counts differ from episode plan: expected={expected}, actual={actual}"
        )
