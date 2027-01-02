"""Build HyperTor's clean/augmented train and held-out test PCAP caches.

The training partition is the outer Train split (typically 80%); HyperTor then
creates its capacity-aware fit/validation sub-split from that same set during
training. This command reports the exact fit/validation counts using the same
validation_indices helper and episode requirements as train.py.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import sys
from pathlib import Path

import numpy as np
from absl import app, flags

from hypertor import common_flags, train as train_lib
from hypertor import aug_flags, pcap_flags, variable_proto_flags  # noqa: F401
from hypertor.core import pcap_cache as pc
from hypertor.core.baseline_validation import validation_indices
from hypertor.core.experiment_logging import configure_experiment_logging, log_dataset_splits
from hypertor.core.run_directories import allocate_run_directory
from hypertor.core.experiment_artifacts import write_commands_file

FLAGS = flags.FLAGS


def _counts(data):
    return {int(label): int(len(values)) for label, values in data.items()}


def _required_per_class(model_config, dataset_config, labels, episode_plan):
    if episode_plan:
        validation_required = episode_plan.get("validation_required_by_class")
        if validation_required:
            return {
                int(label): int(
                    validation_required.get(str(label), validation_required.get(int(label), 0))
                )
                for label in labels
            }
        k_by_class = episode_plan.get("k_shot_by_class", {})
        q_by_class = episode_plan.get("q_query_by_class", {})
        return {
            int(label): int(k_by_class.get(str(label), k_by_class.get(int(label), 0)))
            + int(q_by_class.get(str(label), q_by_class.get(int(label), 0)))
            for label in labels
        }

    n_way = max(1, int(model_config.num_labels))
    support = int(model_config.num_transformer_samples) - int(
        dataset_config.auxiliary_count(n_way)
    )
    query = int(model_config.num_cnn_samples)
    required = math.ceil(support / n_way) + math.ceil(query / n_way)
    return {int(label): int(required) for label in labels}


def main(_argv):
    train_config = train_lib.make_dataset_config()
    if train_config.dataset_name not in pc._DATASETS:
        supported = sorted(set(pc._DATASETS.values()))
        raise ValueError(
            f"unsupported dataset {train_config.dataset_name!r}; supported={supported}"
        )
    if not 0.0 < float(FLAGS.pcap_train_fraction) < 1.0:
        raise ValueError(
            "build_pcap_cache requires --pcap_train_fraction in (0, 1); "
            "use the same value as the experiment launcher (normally 0.8)"
        )

    # The repository's historical default test_dataset is a disjoint legacy
    # label range. For a one-dataset cache build, default to the same dataset
    # and label subset unless --test_dataset was explicitly supplied.
    if FLAGS["test_dataset"].present:
        test_config = train_lib.make_test_dataset_config()
    else:
        test_config = dataclasses.replace(
            train_config,
            ds_split="test",
            tcp_aug_config=None,
        )

    if test_config.dataset_name not in pc._DATASETS:
        raise ValueError(f"unsupported test dataset {test_config.dataset_name!r}")
    if train_config.dataset_name != test_config.dataset_name:
        raise ValueError(
            "build_pcap_cache builds one dataset at a time; "
            f"train={train_config.dataset_name!r}, test={test_config.dataset_name!r}"
        )

    model_config = train_lib.make_layerwise_model_config()
    log_dir = allocate_run_directory(Path(FLAGS.data_numpy_dir) / "logs" /
                                     f"build_pcap_cache_{train_config.dataset_name}" / "runs")
    write_commands_file(log_dir, [sys.executable, "-m", "hypertor.build_pcap_cache", *sys.argv[1:]])
    log_path = log_dir / "experiment.log"
    configure_experiment_logging(
        log_path,
        method="HyperTor PCAP cache builder",
        dataset=train_config.dataset_name,
        config={
            "train_dataset": FLAGS.train_dataset,
            "test_dataset": FLAGS.test_dataset if FLAGS["test_dataset"].present else "same-as-train",
            "data_pcap_dir": FLAGS.data_pcap_dir,
            "data_numpy_dir": FLAGS.data_numpy_dir,
            "pcap_train_fraction": FLAGS.pcap_train_fraction,
            "pcap_val_fraction": FLAGS.pcap_val_fraction,
            "pcap_split_seed": FLAGS.pcap_split_seed,
            "pcap_min_flow_packets": FLAGS.pcap_min_flow_packets,
            "pcap_idle_timeout": FLAGS.pcap_idle_timeout,
            "pcap_active_timeout": FLAGS.pcap_active_timeout,
            "pcap_packet_limit": FLAGS.pcap_packet_limit,
            "pcap_backend": FLAGS.pcap_backend,
            "use_unlabeled": FLAGS.use_unlabeled,
        },
    )

    clean_config = dataclasses.replace(train_config, tcp_aug_config=None)
    clean_train, clean_ids, population_counts = pc.load_pcap_dataset(
        clean_config,
        shape=model_config.flows_shape,
        return_flow_ids=True,
        return_population_counts=True,
    )
    test_data, test_ids = pc.load_pcap_dataset(
        test_config,
        shape=model_config.flows_shape,
        return_flow_ids=True,
    )

    # Build every configured training augmentation view. Validation and test
    # data remain clean and are never augmented.
    augmentation_enabled = any(
        bool(getattr(FLAGS, name, False))
        for name in (
            "simulate_loss",
            "simulate_nagle",
            "simulate_shift",
            "simulate_all",
        )
    )
    view_count = int(FLAGS.simulation_views_per_flow) if augmentation_enabled else 1
    train_view_count = 0
    for view_index in range(view_count):
        view, view_ids = pc.load_pcap_dataset(
            train_config,
            shape=model_config.flows_shape,
            augmentation_view_index=view_index,
            return_flow_ids=True,
        )
        for label in clean_train:
            if not np.array_equal(
                np.asarray(clean_ids[label]).astype(str),
                np.asarray(view_ids[label]).astype(str),
            ):
                raise RuntimeError(
                    f"augmentation view {view_index} changed original flow IDs for class {label}"
                )
        train_view_count += 1
        logging.info(
            "[CACHE VIEW] split=train view=%d/%d shape_by_class=%s",
            view_index + 1,
            view_count,
            {int(label): list(values.shape) for label, values in view.items()},
        )

    labels = sorted(int(label) for label in clean_train)
    episode_plan = None
    if FLAGS.pcap_adaptive_query:
        episode_plan = train_lib.make_pcap_episode_plan(
            population_counts,
            model_config,
            train_config,
            test_config,
        )
    required_by_class = _required_per_class(
        model_config,
        train_config,
        labels,
        episode_plan,
    )
    fit_counts, validation_counts = {}, {}
    for label in labels:
        fit_indices, val_indices = validation_indices(
            len(clean_train[label]),
            label,
            float(FLAGS.pcap_val_fraction),
            int(FLAGS.pcap_split_seed),
            required=required_by_class[label],
            fit_required=1,
        )
        fit_counts[label] = len(fit_indices)
        validation_counts[label] = len(val_indices)

    train_counts = _counts(clean_train)
    test_counts = _counts(test_data)
    log_dataset_splits(
        train_config.dataset_name,
        {
            "outer_train": train_counts,
            "train_fit": fit_counts,
            "validation": validation_counts,
            "test": test_counts,
        },
        details={
            "train_fraction": float(FLAGS.pcap_train_fraction),
            "val_fraction": float(FLAGS.pcap_val_fraction),
            "split_seed": int(FLAGS.pcap_split_seed),
            "labels": labels,
            "population_counts": population_counts,
            "required_by_class": required_by_class,
            "episode_plan": episode_plan,
            "augmentation_views": train_view_count,
            "clean_train_shape_by_class": {
                int(label): list(values.shape) for label, values in clean_train.items()
            },
            "test_shape_by_class": {
                int(label): list(values.shape) for label, values in test_data.items()
            },
            "clean_train_flow_id_counts": _counts(clean_ids),
            "test_flow_id_counts": _counts(test_ids),
        },
    )

    if FLAGS.use_unlabeled:
        unlabeled, unlabeled_ids = pc.load_unlabeled_pcap_dataset(
            train_config,
            shape=model_config.flows_shape,
            return_flow_ids=True,
        )
        logging.info(
            "[UNLABELED POOL] dataset=%s total_flows=%d shape=%s",
            train_config.dataset_name,
            len(unlabeled),
            list(unlabeled.shape),
        )
        logging.info(
            "[UNLABELED IDS] unique=%d",
            len(set(np.asarray(unlabeled_ids).astype(str).tolist())),
        )

    logging.info(
        "[CACHE BUILD COMPLETE] dataset=%s train_views=%d train_fit=%d validation=%d test=%d",
        train_config.dataset_name,
        train_view_count,
        sum(fit_counts.values()),
        sum(validation_counts.values()),
        sum(test_counts.values()),
    )


if __name__ == "__main__":
    app.run(main)
