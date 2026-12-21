"""Plan a common balanced query size from original-flow counts, not test scores."""


def split_counts(total, fraction):
    """Match pcap_cache.split_flow_references exactly."""
    if total < 2 or not 0 < fraction < 1:
        raise ValueError("Need at least two original flows and a valid Train fraction")
    train = min(max(int(total * fraction), 1), total - 1)
    return train, total - train


def plan_queries(
    population, train_labels, test_labels, k, q, train_fraction, val_fraction
):
    """Keep K fixed, and use the same feasible Q in Fit, Validation and Test.

    The only held-out information used here is its stratified class count;
    neither Test feature arrays nor Test performance are required.
    """
    if k < 1 or q < 1 or not 0 <= val_fraction < 1:
        raise ValueError("Require positive K/Q and validation fraction in [0, 1)")
    if not train_labels or not test_labels:
        raise ValueError("Training and testing need at least one selected class")

    train_labels, test_labels = sorted(set(train_labels)), sorted(set(test_labels))
    train_counts, test_counts, limits = {}, {}, []
    for label in sorted(set(train_labels + test_labels)):
        total = int(population.get(label, 0))
        if total < 2:
            raise ValueError(
                f"class {label}: only {total} eligible original flows; cannot split"
            )
        nt, ne = split_counts(total, train_fraction)
        if label in train_labels:
            train_counts[str(label)] = nt
            # Validation and Fit both need K+Q distinct sources.
            limits.append(
                (
                    nt // 2 if val_fraction else nt,
                    label,
                    "Fit/Validation" if val_fraction else "Fit",
                )
            )
        if label in test_labels:
            test_counts[str(label)] = ne
            limits.append((ne, label, "Test"))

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
        "outer_train_counts": train_counts,
        "outer_test_counts": test_counts,
    }


def verify_pool_counts(data, expected, phase):
    actual = {
        label: len(data[int(label)]) if int(label) in data else 0 for label in expected
    }
    if actual != expected:
        raise ValueError(
            f"{phase} original-flow counts differ from episode plan: expected={expected}, actual={actual}"
        )
