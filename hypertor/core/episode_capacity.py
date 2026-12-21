"""Plan disjoint few-shot episodes and minimally rebalance outer splits."""


def required_test_flows(k_shot, q_query, adaptive_query=False):
    """Return the minimum outer-Test population required by an experiment.

    Adaptive-Q runs need only one Query flow in addition to K Support flows;
    the common effective Q is resolved later from the actual Train/Validation/
    Test capacities. Fixed-Q runs must reserve the complete requested episode.
    """
    k, q = int(k_shot), int(q_query)
    if k < 1 or q < 1:
        raise ValueError("k_shot and q_query must be positive")
    return k + (1 if adaptive_query else q)


def rebalance_split_counts(total, fraction, min_test_flows=0, *, label=None):
    """Return ``(train, test, moved)`` after the smallest Train-to-Test move.

    The initial split is exactly ``floor(total * fraction)`` Train rows,
    clamped to leave at least one row on each side. If Test is below the
    requested minimum, only the shortfall is transferred from Train. The
    helper never samples with replacement and never permits an empty pool.
    """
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
    """Return deterministic outer Train/Test counts, optionally reserving Test."""
    train, test, _ = rebalance_split_counts(total, fraction, min_test_flows)
    return train, test


def plan_queries(
    population,
    train_labels,
    test_labels,
    k,
    q,
    train_fraction,
    val_fraction,
    min_test_flows=None,
):
    """Plan a common Q after applying the same minimal Test-capacity rebalance.

    The only held-out information used here is the per-class eligible-flow
    count; neither Test feature arrays nor Test performance are required.
    """
    if k < 1 or q < 1 or not 0 <= val_fraction < 1:
        raise ValueError("Require positive K/Q and validation fraction in [0, 1)")
    if not train_labels or not test_labels:
        raise ValueError("Training and testing need at least one selected class")

    train_labels, test_labels = sorted(set(train_labels)), sorted(set(test_labels))
    train_counts, test_counts = {}, {}
    minimum = k + 1 if min_test_flows is None else int(min_test_flows)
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
    return plan_from_split_counts(
        train_counts, test_counts, k, q, train_fraction, val_fraction
    )


def plan_from_split_counts(
    train_counts, test_counts, k, q, train_fraction, val_fraction
):
    """Shared policy for adapters that already have disjoint original-flow pools.

    Reserve capacity for both Fit and Validation even for pretrained adapters,
    so identical pools and validation settings yield identical Q across methods.
    """
    if k < 1 or q < 1 or not 0 < train_fraction < 1 or not 0 <= val_fraction < 1:
        raise ValueError("Invalid K/Q or split fractions")
    if not train_counts or not test_counts:
        raise ValueError("Training and testing need at least one selected class")
    limits = [
        (
            int(c) // 2 if val_fraction else int(c),
            int(label),
            "Fit/Validation" if val_fraction else "Fit",
        )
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
        "k_shot": k,
        "requested_q_query": q,
        "effective_q_query": effective,
        "train_fraction": train_fraction,
        "val_fraction": val_fraction,
        "outer_train_counts": {str(label): int(c) for label, c in train_counts.items()},
        "outer_test_counts": {str(label): int(c) for label, c in test_counts.items()},
    }


def apply_adaptive_query(args, train_counts, test_counts, *, val_fraction):
    """Resolve once before creating samplers/checkpoints; keep requested Q in results."""
    if not getattr(args, "adaptive_query", False):
        return
    import json

    args.episode_plan = plan_from_split_counts(
        train_counts,
        test_counts,
        args.k_shot,
        args.q_query,
        args.train_fraction,
        val_fraction,
    )
    args.q_query = args.episode_plan["effective_q_query"]
    print("[EPISODE PLAN] " + json.dumps(args.episode_plan, sort_keys=True), flush=True)


def query_metadata(args):
    plan = getattr(args, "episode_plan", None)
    return dict(
        requested_q_query=plan["requested_q_query"] if plan else args.q_query,
        effective_q_query=args.q_query,
        episode_plan=plan,
    )


def verify_pool_counts(data, expected, phase):
    actual = {
        label: len(data[int(label)]) if int(label) in data else 0 for label in expected
    }
    if actual != expected:
        raise ValueError(
            f"{phase} original-flow counts differ from episode plan: expected={expected}, actual={actual}"
        )
