"""Meta training binary."""

import os
import functools
from typing import cast, Optional
import time
import json
import dataclasses
import random
import hashlib
import sys
from pathlib import Path

import numpy as np
from absl import app, flags, logging
import torch
import torch.distributed as dist

from hypertor import common_flags
from hypertor import pcap_flags
from hypertor import eval_model_flags  # pylint:disable=unused-import
from hypertor import variable_proto_flags  # pylint:disable=unused-import
from hypertor import aug_flags  # pylint:disable=unused-import

from hypertor.core import common
from hypertor.core.experiment_logging import log_result, configure_experiment_logging
from hypertor.core.experiment_artifacts import write_commands_file
from hypertor.core.run_directories import (
    allocate_run_directory, claim_run_directory, lock_training_directory, resolve_output_dir,
)
from hypertor.core import common_ht
from hypertor.core.initialization import init_glorot_uniform
from hypertor.core import layerwise
from hypertor.core import layerwise_defs  # pylint:disable=unused-import
from hypertor.core import train_lib
from hypertor.core import util
from hypertor.core import multi_flow_context
from hypertor.variable_proto import common_vp
from hypertor.variable_proto.receptive_field import compute_proto_layer_rf_info
from hypertor.aug.tcp import tor
from hypertor.core.baseline_validation import validation_indices
from hypertor.core.episode_capacity import (
    plan_queries,
    required_test_flows,
    verify_pool_counts,
)
from hypertor.core.pcap_cache import HYPERTOR_FEATURE_NAMES, load_pcap_dataset
from hypertor.sequence_config import resolve_sequence_length

FLAGS = flags.FLAGS


def make_variable_proto_config():
    return common_vp.ProtoTrainConfig(
        warm_epochs=FLAGS.warmup_steps,
        push_freq=FLAGS.push_freq,
        push_start=FLAGS.push_start,
        push_last_steps=FLAGS.push_last_steps,
        push_warmup_steps=FLAGS.push_warmup_steps,
        lr_last_layer=FLAGS.lr_last_layer,
        lr_proto_layer=FLAGS.lr_proto_layer,
        lr_conv_layer=FLAGS.lr_conv_layer,
        joint_lr_step_size=FLAGS.joint_lr_step_size,
        joint_lr_gamma=FLAGS.joint_lr_gamma,
        prototypes=FLAGS.prototypes,
        prototype_size=FLAGS.prototype_size,
        prototype_activation_func=FLAGS.prototype_activation_func,
        coef_cross_entropy=FLAGS.coef_cross_entropy,
        coef_cluster_cost=FLAGS.coef_cluster_cost,
        coef_separation_cost=FLAGS.coef_separation_cost,
        coef_reg_protos=FLAGS.coef_reg_protos,
        coef_reg_last=FLAGS.coef_reg_last,
        adaptive_proto_allocation=FLAGS.adaptive_proto_allocation,
    )


def _is_omniglot_dataset(dataset_spec=None):
    dataset_spec = dataset_spec or FLAGS.train_dataset
    dataset_name, _ = util.parse_dataset_spec(str(dataset_spec))
    return dataset_name.lower() == "omniglot"


def make_train_config():
    # Omniglot follows the upstream train/evaluate split: evaluation is run
    # separately after training, rather than probing held-out classes per step.
    monitor_test = not bool(FLAGS.pcap_train_fraction) and not _is_omniglot_dataset()
    return common.TrainConfig(
        train_steps=FLAGS.train_steps,
        steps_between_saves=FLAGS.steps_between_saves,
        monitor_test=monitor_test,
        validation_every=FLAGS.pcap_val_every
        if FLAGS.pcap_train_fraction and FLAGS.pcap_val_fraction
        else 0,
        validation_episodes=FLAGS.pcap_val_episodes,
        validation_seed=FLAGS.eval_seed + 1,
    )


def make_optimizer_config():
    return common.OptimizerConfig(
        optimizer=FLAGS.optimizer,
        learning_rate=FLAGS.learning_rate,
        learning_momentum=FLAGS.learning_momentum,
        lr_decay_steps=FLAGS.learning_rate_decay_steps,
        lr_decay_rate=FLAGS.learning_rate_decay_rate,
        push_warmup_steps=FLAGS.push_warmup_steps,
    )


def _common_model_config():
    """Returns the spatial input shape for traffic or image datasets."""
    if _is_omniglot_dataset():
        if int(FLAGS.image_size) < 16:
            raise ValueError("--image_size must be at least 16 for the 4-layer Omniglot CNN")
        flows_shape = (int(FLAGS.image_size), int(FLAGS.image_size))
    else:
        flows_shape = util.normalize_absl_list(FLAGS.flows_shape)
        flows_shape = (flows_shape[0], resolve_sequence_length(
            FLAGS.seqlen, FLAGS.flows_shape, FLAGS.tcpsim_target_seq_len
        ))
        if flows_shape[0] != len(HYPERTOR_FEATURE_NAMES):
            raise ValueError(
                "HyperTor traffic input must use exactly these three features: "
                f"{', '.join(HYPERTOR_FEATURE_NAMES)}. "
                "Set --flows_shape=3,T; image datasets use --image_size instead."
            )
    return {
        "num_transformer_samples": FLAGS.samples_transformer,
        "num_cnn_samples": FLAGS.samples_cnn,
        "num_labels": FLAGS.num_labels,
        "flows_shape": flows_shape,
        "cnn_model_name": FLAGS.cnn_model_name,
        "embedding_dim": FLAGS.embedding_dim,
        "cnn_dropout_rate": FLAGS.cnn_dropout_rate,
        "use_decoder": FLAGS.use_decoder,
        "add_trainable_weights": FLAGS.add_trainable_weights,
        "var_reg_weight": FLAGS.weight_variation_regularization,
        "transformer_activation": FLAGS.transformer_activation,
        "transformer_nonlinearity": FLAGS.transformer_nonlinearity,
        "cnn_activation": FLAGS.cnn_activation,
        "default_num_channels": FLAGS.default_num_channels,
        "shared_fe_dropout": FLAGS.shared_fe_dropout,
        "fe_dropout": FLAGS.fe_dropout,
    }


def make_layerwise_model_config():
    """Makes layerwise model config."""
    if not FLAGS.num_layerwise_features:
        num_features = None
    else:
        num_features = int(FLAGS.num_layerwise_features)

    if FLAGS.lw_weight_allocation == "spatial":
        weight_allocation = common_ht.WeightAllocation.SPATIAL
    elif FLAGS.lw_weight_allocation == "output":
        weight_allocation = common_ht.WeightAllocation.OUTPUT_CHANNEL
    else:
        raise ValueError(
            f'Unknown `lw_weight_allocation` flag value "{FLAGS.lw_weight_allocation}"'
        )

    is_omniglot = _is_omniglot_dataset()
    if is_omniglot:
        logging.info(
            "[OMNIGLOT MODEL] Using grayscale images, the 2-D shared feature "
            "extractor, reference BatchNorm semantics, and the vanilla "
            "HyperTransformer head (no DarkFlow or variable prototypes)."
        )

    return common_ht.LayerwiseModelConfig(
        feature_layers=2,
        query_key_dim_frac=FLAGS.lw_key_query_dim,
        value_dim_frac=FLAGS.lw_value_dim,
        internal_dim_frac=FLAGS.lw_inner_dim,
        num_layers=FLAGS.num_layers,
        heads=FLAGS.heads,
        kernel_size=common_flags.KERNEL_SIZE.value,
        stride=common_flags.STRIDE.value,
        dropout_rate=FLAGS.dropout_rate,
        num_features=num_features,
        nonlinear_feature=FLAGS.lw_use_nonlinear_feature,
        weight_allocation=weight_allocation,
        generate_bn=FLAGS.lw_generate_bn,
        generate_bias=FLAGS.lw_generate_bias,
        generate_last_layer_bias=FLAGS.lw_generate_last_layer_bias,
        shared_feature_extractor=FLAGS.shared_feature_extractor,
        shared_input_dim=1 if is_omniglot else FLAGS.shared_input_dim,
        shared_features_dim=FLAGS.shared_features_dim,
        separate_bn_vars=FLAGS.separate_evaluation_bn_vars,
        shared_feature_extractor_padding=FLAGS.shared_feature_extractor_padding,
        label_smoothing=FLAGS.label_smoothing,
        generator=FLAGS.layerwise_generator,
        train_heads=FLAGS.warmup_steps > 0,
        max_prob_remove_unlabeled=(
            FLAGS.max_prob_remove_unlabeled if FLAGS.use_unlabeled else 0.0
        ),
        max_prob_remove_labeled=FLAGS.max_prob_remove_labeled,
        number_of_trained_cnn_layers=(common_flags.NUMBER_OF_TRAINED_CNN_LAYERS.value),
        skip_last_nonlinearity=FLAGS.transformer_skip_last_nonlinearity,
        l2_reg_weight=FLAGS.l2_reg_weight,
        logits_feature_extractor=FLAGS.logits_feature_extractor,
        shared_head_weight=common_flags.SHARED_HEAD_WEIGHT.value,
        use_shared_head=(
            common_flags.PRETRAIN_SHARED_FEATURE.value
            or common_flags.SHARED_HEAD_WEIGHT.value > 0
        ),
        use_darkflow=False if is_omniglot else FLAGS.use_darkflow,
        use_variable_proto=False if is_omniglot else FLAGS.use_variable_proto,
        prototype_activation_func=FLAGS.prototype_activation_func,
        use_prior_proto=FLAGS.use_prior_proto,
        use_l_mask=FLAGS.use_l_mask,
        use_class_specific=FLAGS.use_class_specific,
        **_common_model_config(),
    )


def _pcap_min_test_flows():
    """Derive the per-class Test minimum from the current episode flags."""
    if not FLAGS.pcap_train_fraction:
        return 0
    n = int(FLAGS.num_labels)
    unlabeled = int(FLAGS.unlabeled_samples_per_class) if FLAGS.use_unlabeled else 0
    total = int(FLAGS.unlabeled_samples_per_episode) if FLAGS.use_unlabeled else 0
    if min(unlabeled, total) < 0 or (unlabeled and total):
        raise ValueError("Specify one nonnegative unlabeled budget")
    labeled_support = int(FLAGS.samples_transformer) - (total or n * unlabeled)
    if n < 1 or labeled_support < n or labeled_support % n:
        raise ValueError(
            "PCAP flow-disjoint episodes require an integral positive labeled "
            "Support count per class"
        )
    if int(FLAGS.samples_cnn) < n or int(FLAGS.samples_cnn) % n:
        raise ValueError(
            "PCAP flow-disjoint episodes require an integral positive Query count per class"
        )
    k = labeled_support // n
    q = int(FLAGS.samples_cnn) // n
    return required_test_flows(k, q, FLAGS.pcap_adaptive_query)


def _pcap_options_for_dataset(dataset_name: str) -> dict:
    return {} if dataset_name.lower() == "omniglot" else pcap_flags.options()


def _validate_dataset_source(dataset_name: str, rotate_by_90: bool = False) -> str:
    """Require DarkFlow for traffic data and keep image-only transforms scoped."""
    is_omniglot = dataset_name.lower() == "omniglot"
    if is_omniglot and FLAGS.pcap_train_fraction:
        raise ValueError("--pcap_train_fraction is only valid for PCAP traffic datasets")
    if not is_omniglot and not FLAGS.data_pcap_dir:
        raise ValueError(
            f"Traffic dataset {dataset_name!r} requires --data_pcap_dir. "
            "Traffic samples are extracted and cached exclusively through DarkFlow; "
            "legacy pre-extracted .npy flow caches are no longer supported."
        )
    if rotate_by_90 and not is_omniglot:
        raise ValueError("--random_rotate_by_90 is an Omniglot image augmentation only")
    return "" if is_omniglot else FLAGS.data_pcap_dir


def make_dataset_config(dataset_spec=""):
    if not dataset_spec:
        dataset_spec = FLAGS.train_dataset
    dataset, label_set = util.parse_dataset_spec(dataset_spec)
    if label_set is None:
        label_set = list(range(FLAGS.use_labels))
    pcap_path = _validate_dataset_source(dataset, FLAGS.random_rotate_by_90)
    return common_ht.DatasetConfig(
        dataset_name=dataset,
        use_label_subset=label_set,
        ds_split="train",
        tcp_aug_config=tor.make_tcp_augmentation_config(),
        smooth_probability=FLAGS.smooth_probability,
        negate_probability=FLAGS.negate_probability,
        rotate_by_90=FLAGS.random_rotate_by_90,
        per_label_augmentation=FLAGS.per_label_augmentation,
        cache_path=FLAGS.data_numpy_dir,
        pcap_path=pcap_path,
        balanced_batches=FLAGS.balanced_batches,
        shuffle_labels_seed=FLAGS.shuffle_labels_seed,
        augment_individually=FLAGS.augment_samples_individually,
        num_unlabeled_per_class=(
            FLAGS.unlabeled_samples_per_class if FLAGS.use_unlabeled else 0
        ),
        num_unlabeled_per_episode=(
            FLAGS.unlabeled_samples_per_episode if FLAGS.use_unlabeled else 0
        ),
        num_samples_per_label=FLAGS.samples_per_label,
        pcap_options=_pcap_options_for_dataset(dataset),
        pcap_train_fraction=FLAGS.pcap_train_fraction,
        pcap_split_seed=FLAGS.pcap_split_seed,
        pcap_min_test_flows=_pcap_min_test_flows(),
    )


def _default(new: float, default: float):
    return new if new >= 0 else default


def make_test_dataset_config(dataset_spec=""):
    if not dataset_spec:
        dataset_spec = FLAGS.test_dataset
    dataset, label_set = util.parse_dataset_spec(dataset_spec)
    if label_set is None:
        raise ValueError("Test dataset should specify a set of labels.")
    pcap_path = _validate_dataset_source(dataset, FLAGS.test_random_rotate_by_90)
    return common_ht.DatasetConfig(
        dataset_name=dataset,
        use_label_subset=label_set,
        ds_split="test" if FLAGS.pcap_train_fraction else FLAGS.test_split,
        tcp_aug_config=tor.make_tcp_augmentation_config(),
        smooth_probability=0.0
        if FLAGS.pcap_train_fraction
        else _default(FLAGS.test_smooth_probability, FLAGS.smooth_probability),
        negate_probability=0.0
        if FLAGS.pcap_train_fraction
        else _default(FLAGS.test_negate_probability, FLAGS.negate_probability),
        rotate_by_90=(
            False
            if FLAGS.pcap_train_fraction
            else FLAGS.test_random_rotate_by_90
        ),
        per_label_augmentation=False
        if FLAGS.pcap_train_fraction
        else FLAGS.test_per_label_augmentation,
        balanced_batches=FLAGS.balanced_batches,
        shuffle_labels_seed=FLAGS.shuffle_labels_seed,
        cache_path=FLAGS.data_numpy_dir,
        pcap_path=pcap_path,
        num_unlabeled_per_class=(
            FLAGS.unlabeled_samples_per_class if FLAGS.use_unlabeled else 0
        ),
        num_unlabeled_per_episode=(
            FLAGS.unlabeled_samples_per_episode if FLAGS.use_unlabeled else 0
        ),
        num_samples_per_label=FLAGS.samples_per_label,
        pcap_options=_pcap_options_for_dataset(dataset),
        pcap_train_fraction=FLAGS.pcap_train_fraction,
        pcap_split_seed=FLAGS.pcap_split_seed,
        pcap_min_test_flows=_pcap_min_test_flows(),
    )


def create_layerwise_model(
    train_config: common.TrainConfig,
    model_config: common_ht.LayerwiseModelConfig,
    dataset: common_ht.DatasetSamples,
    optim_config: common.OptimizerConfig,
):
    """Creates a hierarchical Transformer-CNN model."""
    logging.info(f"{util.get_ddp_msg()}Building the model...")

    model = layerwise.build_model(
        model_config.cnn_model_name,
        model_config=model_config,
        dataset=dataset,
    )
    # Run `setup()` to create all layers / transformer / BN, etc.
    # Use `torch.no_grad()` to avoid constructing unnecessary gradient graphs
    with torch.no_grad():
        model.setup(
            dataset.transformer_samples,
            dataset.transformer_labels,
            mask=dataset.transformer_masks,
            mask_random_samples=True,
            enable_fe_dropout=True,
            only_shared_feature=False,
        )
    # TensorFlow tf.layers.Dense/Conv2D use GlorotUniform kernels and zero
    # biases. Apply that initializer after setup(), which materializes the
    # model's lazily-created PyTorch modules.
    model.apply(init_glorot_uniform)
    optimizer, scheduler = util.make_optimizer(train_config, optim_config, model)

    return common.TrainState(
        model=model,
        optimizer=optimizer,
        joint_optimizer=optimizer,
        warm_optimizer=optimizer,
        last_layer_optimizer=optimizer,
        scheduler=scheduler,
        joint_scheduler=scheduler,
        checkpoint_dir=FLAGS.train_log_dir,
    )


def create_shared_feature_model(
    train_config: common.TrainConfig,
    model_config: common_ht.LayerwiseModelConfig,
    dataset: common_ht.DatasetSamples,
    optim_config: common.OptimizerConfig,
):
    """Creates an flow feature extractor model for pre-training."""
    logging.info(f"{util.get_ddp_msg()}Building the model...")

    model = layerwise.build_model(
        model_config.cnn_model_name,
        model_config=model_config,
        dataset=dataset,
    )
    with torch.no_grad():
        model.setup(
            dataset.transformer_samples,
            dataset.transformer_labels,
            dataset.transformer_masks,
            mask_random_samples=True,
            enable_fe_dropout=True,
            only_shared_feature=True,
        )
    model.apply(init_glorot_uniform)
    optimizer, scheduler = util.make_optimizer(train_config, optim_config, model)

    return common.TrainState(
        model=model,
        optimizer=optimizer,
        joint_optimizer=optimizer,
        warm_optimizer=optimizer,
        last_layer_optimizer=optimizer,
        scheduler=scheduler,
        joint_scheduler=scheduler,
        checkpoint_dir=FLAGS.train_log_dir,
    )


def restore_shared_features(
    model: "layerwise.LayerwiseModel",
    checkpoint: Optional[str] = None,
) -> Optional["layerwise.LayerwiseModel"]:
    """Restores shared feature extractor variables from a checkpoint."""
    checkpoint = checkpoint or common_flags.RESTORE_SHARED_FEATURES_FROM.value
    if not checkpoint:
        return None

    # The parameter names in the current model
    model_state: dict[str, torch.Tensor] = model.state_dict()
    # Get shared features / head
    shared_keys = [
        k
        for k in model_state.keys()
        if k.startswith("shared_feature_extractor.") or k.startswith("shared_head.")
    ]
    if not shared_keys:
        return None

    loaded_vars = util.load_variables(
        checkpoint,
        var_list=shared_keys,
        map_location="cpu",
    )
    # `strict=False` → Load only what exists
    model.load_state_dict(loaded_vars, strict=False)

    return model


def restore_variable_proto(
    model_config: common_ht.LayerwiseModelConfig,
    checkpoint: Optional[str] = None,
) -> Optional["common_vp.VariableProtoState"]:
    """Restores variable prototype variables from a checkpoint."""
    if not model_config.use_variable_proto:
        return None
    ckpt_path = util.latest_checkpoint(checkpoint or FLAGS.train_log_dir)
    if not ckpt_path:
        return None
    data = torch.load(ckpt_path, map_location="cpu")

    return common_vp.VariableProtoState(
        step_updated=int(data.get("step_updated", 0)),
        prototype_shape=tuple(data.get("prototype_shape", (0, 0, 0, 0))),
        prototype_class_identity=data.get(
            "prototype_class_identity", torch.zeros(0, 0)
        ),
        prototype_ids_per_class=data.get("prototype_ids_per_class", {}),
    )


def make_pcap_episode_plan(population, model_config, train_cfg, test_cfg):
    """Plan using the cache's full-population counts (not held-out tensors)."""
    n = model_config.num_labels
    labeled_support = (
        model_config.num_transformer_samples - train_cfg.auxiliary_count(n)
    )
    if (
        n < 1
        or not train_cfg.pcap_train_fraction
        or train_cfg.dataset_name != test_cfg.dataset_name
        or train_cfg.auxiliary_count(n) != test_cfg.auxiliary_count(n)
        or labeled_support % n
        or model_config.num_cnn_samples % n
        or FLAGS.samples_cnn != FLAGS.eval_batch_size
    ):
        raise ValueError(
            "Adaptive K/Q requires a shared PCAP split and integral per-class requested Support/Query counts"
        )

    tr = train_cfg.use_label_subset or list(population)
    te = test_cfg.use_label_subset or list(population)
    if min(len(set(tr)), len(set(te))) < n:
        raise ValueError("N-way exceeds the selected class count")

    return plan_queries(
        population,
        tr,
        te,
        labeled_support // n,
        model_config.num_cnn_samples // n,
        train_cfg.pcap_train_fraction,
        FLAGS.pcap_val_fraction,
        min_test_flows=required_test_flows(
            labeled_support // n,
            model_config.num_cnn_samples // n,
            adaptive_query=True,
        ),
        adapt_k=True,
    )


def train(
    train_config: common.TrainConfig,
    optimizer_config: common.OptimizerConfig,
    dataset_config: common_ht.DatasetConfig,
    test_dataset_config: common_ht.DatasetConfig,
    model_config: common_ht.LayerwiseModelConfig,
    variable_proto_config: common_vp.ProtoTrainConfig,
):
    """Main function training the model."""
    logging.info(f"{util.get_ddp_msg()}Creating the dataset...")

    if not 1 <= FLAGS.simulation_views_per_flow <= 4:
        raise ValueError("--simulation_views_per_flow must be in [1, 4]")
    tcp_augmentation_enabled = dataset_config.tcp_aug_config is not None and any(
        getattr(dataset_config.tcp_aug_config, name)
        for name in (
            "simulate_nagle",
            "simulate_packet_shift",
            "simulate_packet_loss",
            "simulate_packet_duplication",
        )
    )
    if _is_omniglot_dataset() and tcp_augmentation_enabled:
        raise ValueError("TCP flow simulation flags cannot be used with Omniglot images")
    if (
        dataset_config.pcap_path
        and tcp_augmentation_enabled
        and FLAGS.simulation_views_per_flow > 1
        and not dataset_config.pcap_train_fraction
    ):
        raise ValueError(
            "Multiple TCP augmentation views require a positive "
            "--pcap_train_fraction so original Flow IDs can keep all views "
            "together. Set --simulation_views_per_flow=1 for legacy caches."
        )

    if (
        dataset_config.pcap_path
        and FLAGS.pcap_adaptive_query
        and not dataset_config.pcap_train_fraction
    ):
        raise ValueError("Adaptive PCAP K/Q requires a positive --pcap_train_fraction")
    if dataset_config.pcap_path:
        if dataset_config.num_samples_per_label == 0:
            logging.info(
                "[PCAP SELECTION] samples_per_label=0: keep every Eligible "
                "original flow in the sampling pool"
            )
        else:
            logging.warning(
                "[PCAP SELECTION] samples_per_label=%d: this run is capped and "
                "does NOT use every Eligible flow",
                dataset_config.num_samples_per_label,
            )
        if not dataset_config.pcap_train_fraction:
            logging.warning(
                "[PCAP SPLIT] pcap_train_fraction=0: no flow-disjoint "
                "Train/Validation/Test split is active; use "
                "--pcap_train_fraction=0.8 --pcap_val_fraction=0.1 for "
                "held-out evaluation"
            )

    # ALL data
    numpy_arr = (
        None
        if dataset_config.pcap_train_fraction
        else train_lib.make_numpy_array(
            data_config=dataset_config,
            batch_size=model_config.num_transformer_samples,
            flows_shape=model_config.flows_shape,
        )
    )

    test_numpy_arr = numpy_arr
    run_signature = None
    episode_plan = None
    if dataset_config.pcap_train_fraction:
        # Hash the actual aligned training data, flags, and identity partition.
        # Never resume a checkpoint trained with the historical data protocol.
        numpy_arr, aug_ids = load_pcap_dataset(
            dataset_config, model_config.flows_shape, return_flow_ids=True
        )
        augmented_view_arrays = [numpy_arr]
        if tcp_augmentation_enabled:
            for view_index in range(1, FLAGS.simulation_views_per_flow):
                view_data, view_ids = load_pcap_dataset(
                    dataset_config,
                    model_config.flows_shape,
                    return_flow_ids=True,
                    augmentation_view_index=view_index,
                )
                for label in numpy_arr:
                    if not np.array_equal(aug_ids[label], view_ids[label]):
                        raise RuntimeError(
                            "TCP augmentation variants do not share the same "
                            f"original Flow IDs for class {label}"
                        )
                augmented_view_arrays.append(view_data)
        if (
            not 0 <= FLAGS.pcap_val_fraction < 1
            or min(FLAGS.pcap_val_every, FLAGS.pcap_val_episodes) < 1
        ):
            raise ValueError("Invalid PCAP validation configuration")
        clean_aug = dataclasses.replace(
            dataset_config.tcp_aug_config,
            simulate_nagle=False,
            simulate_packet_shift=False,
            simulate_packet_loss=False,
            simulate_packet_duplication=False,
        )
        clean_cfg = dataclasses.replace(
            dataset_config,
            tcp_aug_config=clean_aug,
            smooth_probability=0.0,
            negate_probability=0.0,
            per_label_augmentation=False,
            augment_individually=False,
        )
        if FLAGS.pcap_adaptive_query:
            clean, clean_ids, population = load_pcap_dataset(
                clean_cfg,
                model_config.flows_shape,
                return_flow_ids=True,
                return_population_counts=True,
            )
            episode_plan = make_pcap_episode_plan(
                population, model_config, dataset_config, test_dataset_config
            )
            verify_pool_counts(clean, episode_plan["outer_train_counts"], "Train")
            support_map = {
                int(label): int(value)
                for label, value in episode_plan["k_shot_by_class"].items()
            }
            query_map = {
                int(label): int(value)
                for label, value in episode_plan["q_query_by_class"].items()
            }
            dataset_config = dataclasses.replace(
                dataset_config,
                pcap_support_per_class=support_map,
                pcap_query_per_class=query_map,
            )
            logging.info("[EPISODE PLAN] %s", json.dumps(episode_plan, sort_keys=True))
        else:
            clean, clean_ids = load_pcap_dataset(
                clean_cfg, model_config.flows_shape, return_flow_ids=True
            )
        fit, clean_fit, val = {}, {}, {}
        fit_augmented_views = {} if tcp_augmentation_enabled else None
        n = model_config.num_labels
        if episode_plan is not None:
            required = {
                int(label): int(episode_plan["k_shot_by_class"][str(label)])
                + int(episode_plan["q_query_by_class"][str(label)])
                for label in episode_plan["k_shot_by_class"]
            }
        else:
            support = (
                model_config.num_transformer_samples
                - dataset_config.auxiliary_count(n)
            )
            required = (support + n - 1) // n + (
                model_config.num_cnn_samples + n - 1
            ) // n
        signature_flags = FLAGS.flag_values_dict()
        # Output routing and explicit resume are not model/data changes.
        for key in ("run_dir_exact", "resume"):
            signature_flags.pop(key, None)
        signature = hashlib.sha256(
            json.dumps(signature_flags, sort_keys=True, default=str).encode()
        )
        if episode_plan is not None:
            signature.update(json.dumps(episode_plan, sort_keys=True).encode())
        for label in dataset_config.use_label_subset or list(numpy_arr):
            if clean[label].shape != numpy_arr[label].shape or not np.array_equal(
                clean_ids[label], aug_ids[label]
            ):
                raise RuntimeError("Clean/augmented Flow views are not aligned")
            for view_data in augmented_view_arrays:
                if view_data[label].shape != clean[label].shape:
                    raise RuntimeError(
                        f"Augmentation view shape mismatch for class {label}"
                    )
            # Raw rows are ordered by original capture path and flow ordinal.
            a, b = validation_indices(
                len(clean[label]),
                label,
                FLAGS.pcap_val_fraction,
                dataset_config.pcap_split_seed,
                required,
            )
            for array in (clean_ids[label], clean[label], a, b):
                signature.update(str(array.shape).encode())
                signature.update(array.tobytes())
            fit[label], clean_fit[label], val[label] = (
                augmented_view_arrays[0][label][a],
                clean[label][a],
                clean[label][b],
            )
            for view_index, view_data in enumerate(augmented_view_arrays):
                signature.update(f"augmentation-view-{view_index}".encode())
                signature.update(str(view_data[label][a].shape).encode())
                signature.update(view_data[label][a].tobytes())
            if fit_augmented_views is not None:
                fit_augmented_views[label] = np.stack(
                    [view_data[label][a] for view_data in augmented_view_arrays],
                    axis=1,
                )
            logging.info("class=%s fit=%s validation=%s", label, len(a), len(b))
        run_signature = signature.hexdigest()
        prior = util.latest_checkpoint(FLAGS.train_log_dir)
        if (
            prior
            and torch.load(prior, map_location="cpu").get("run_signature")
            != run_signature
        ):
            raise RuntimeError(
                "Checkpoint data/config differs from this run; use a fresh --train_log_dir"
            )
        numpy_arr = fit
        dataset_config = dataclasses.replace(
            dataset_config,
            clean_views=clean_fit,
            augmented_views=fit_augmented_views,
        )
        # Do not even load outer Test during optimization. Validation uses the
        # outer Train's clean rows and the train-side auxiliary capture, if needed.
        test_numpy_arr = val if train_config.validation_every else fit
        test_dataset_config = clean_cfg
        if episode_plan is not None:
            test_dataset_config = dataclasses.replace(
                test_dataset_config,
                pcap_support_per_class=support_map,
                pcap_query_per_class=query_map,
            )

    train_batch_provider, val_batch_provider = (
        multi_flow_context.build_batch_providers(
            numpy_arr,
            model_config,
            dataset_config,
            test_dataset_config=test_dataset_config,
            test_numpy_arr=test_numpy_arr,
            enabled=FLAGS.use_unlabeled,
            train_path=FLAGS.data_unlabeled_pcap_dir,
            train_label_map=FLAGS.unlabeled_pcap_label_map,
            validation_fraction=FLAGS.pcap_val_fraction
            if dataset_config.pcap_train_fraction and train_config.validation_every
            else 0.0,
            pretrain_shared_feature=common_flags.PRETRAIN_SHARED_FEATURE.value,
        )
    )

    # Exclude PCAP parsing, cache construction and auxiliary loading from training cost.
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    training_started = time.perf_counter()

    # Variable prototype
    vp_state = restore_variable_proto(model_config)
    if vp_state:
        step_updated = vp_state.step_updated
        num_prototypes = vp_state.prototype_shape[0]
        prototype_shape = vp_state.prototype_shape
        prototype_class_identity = vp_state.prototype_class_identity
        prototype_ids_per_class = vp_state.prototype_ids_per_class
    elif model_config.use_variable_proto:
        # Number of epochs already computed
        step_updated = 0
        num_classes = model_config.num_labels
        num_prototypes = num_classes * variable_proto_config.prototypes
        prototype_shape = (
            num_prototypes,
            model_config.default_num_channels,
            variable_proto_config.prototype_size[0],
            variable_proto_config.prototype_size[1],
        )
        """
        e.g.
        num_classes = 5
        num_prototypes = 5
            ↓
        prototype_class_identity = [
            [1, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
        ]
            ↓
        [
            [1, 0, 0, 0, 0],  # class 0
            [0, 1, 0, 0, 0],  # class 1
            [0, 0, 1, 0, 0],  # class 2
            [0, 0, 0, 1, 0],  # class 3
            [0, 0, 0, 0, 1],  # class 4
            [0, 0, 1, 0, 0],  # New prototype → class 2
        ]

        e.g.
        num_classes = 5
            ↓
        prototype_ids_per_class = {
            0: [0],
            1: [1],
            2: [2],
            3: [3],
            4: [4],
        }
            ↓
        prototype_ids_per_class = {
            0: [0],
            1: [1],
            2: [2, 5],  # Class 2 now have 2 prototype
            3: [3],
            4: [4],
        }
        """
        prototype_class_identity = torch.zeros(num_prototypes, num_classes)
        prototype_ids_per_class = {}
        for i in range(num_classes):
            start = i * variable_proto_config.prototypes
            end = (i + 1) * variable_proto_config.prototypes

            prototype_class_identity[start:end, i] = 1
            prototype_ids_per_class[i] = list(range(start, end))
    else:
        step_updated = 0
        prototype_shape = None
        prototype_class_identity = None
        prototype_ids_per_class = None

    # Train the model with new prototypes
    update_kurt = True
    updating_vp = False
    while update_kurt:
        logging.info(f"{util.get_ddp_msg()}Start Training...")

        _args = {
            "dataset": train_batch_provider(),
            "optim_config": optimizer_config,
        }
        # For variable prototype
        if model_config.use_variable_proto:
            assert prototype_shape is not None
            assert prototype_class_identity is not None
            assert prototype_ids_per_class is not None
            model_config.prototype_shape = prototype_shape
            model_config.prototype_class_identity = prototype_class_identity
            model_config.prototype_ids_per_class = prototype_ids_per_class

        if common_flags.PRETRAIN_SHARED_FEATURE.value:
            create_model = functools.partial(
                create_shared_feature_model,
                model_config=model_config,
                train_config=train_config,
            )
        else:
            create_model = functools.partial(
                create_layerwise_model,
                model_config=model_config,
                train_config=train_config,
            )
        state = create_model(**_args)
        state.run_signature = run_signature
        state.episode_plan = episode_plan

        if model_config.use_variable_proto:
            state.vp_state = common_vp.VariableProtoState(
                step_updated=step_updated,
                prototype_shape=prototype_shape,
                prototype_class_identity=prototype_class_identity,
                prototype_ids_per_class=prototype_ids_per_class,
            )
        # This will update the values of state
        restored = common.init_training(state, updating_vp)
        if not restored:
            model = restore_shared_features(
                model=cast(layerwise.LayerwiseModel, state.model),
            )
            if model:
                state.model = model
        assert isinstance(state.model, layerwise.LayerwiseModel)

        if (
            model_config.use_variable_proto
            and not variable_proto_config.adaptive_proto_allocation
        ):
            expected_p = variable_proto_config.prototypes
            num_classes = model_config.num_labels

            assert prototype_shape is not None
            assert prototype_class_identity is not None
            assert prototype_ids_per_class is not None

            expected_total = num_classes * expected_p
            if prototype_shape[0] != expected_total:
                raise ValueError(
                    f"Expected {expected_total} prototypes, "
                    f"but got {prototype_shape[0]}. "
                    "Check the checkpoint and train_log_dir."
                )
            counts = prototype_class_identity.sum(dim=0)
            if counts.numel() != num_classes or not torch.all(counts == expected_p):
                raise ValueError(
                    f"Fixed-{expected_p} requires exactly "
                    f"{expected_p} prototypes per class, "
                    f"but got {counts.tolist()}."
                )
            for c in range(num_classes):
                if len(prototype_ids_per_class.get(c, [])) != expected_p:
                    raise ValueError(f"Invalid prototype IDs for class {c}.")
            logging.info(
                f"Fixed prototype allocation: "
                f"{expected_p} prototypes per class, "
                f"{expected_total} prototypes in total."
            )

        if model_config.use_variable_proto:
            layer_filter_sizes, layer_strides, layer_paddings = state.model.conv_info()
            proto_layer_rf_info = compute_proto_layer_rf_info(
                input_size=model_config.flows_shape,
                layer_filter_sizes=layer_filter_sizes,
                layer_strides=layer_strides,
                layer_paddings=layer_paddings,
                prototype_kernel_size=prototype_shape[2],
            )

            proto_layer = state.model.layers[-2]
            assert isinstance(proto_layer, layerwise.VariableProtoLayer)
            proto_layer.num_prototypes = prototype_shape[0]
            proto_layer.proto_layer_rf_info = proto_layer_rf_info
            model_config.proto_layer_rf_info = proto_layer_rf_info

        (
            update_kurt,
            step_updated,
            prototype_shape,
            prototype_class_identity,
            prototype_ids_per_class,
        ) = common.train(
            train_config=train_config,
            model_config=model_config,
            variable_proto_config=variable_proto_config,
            default_optimizer_config=optimizer_config,
            state=state,
            batch_provider=(train_batch_provider, val_batch_provider),
        )
        updating_vp = True
        del state
        torch.cuda.empty_cache()

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    return time.perf_counter() - training_started


def _prepare_training_run():
    """Rank zero reserves the output, then shares it with every DDP rank."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    shared = [None]
    if rank == 0:
        try:
            root = Path(FLAGS.train_log_dir).expanduser().resolve()
            if FLAGS.resume:
                if not root.is_dir() or not util.latest_checkpoint(str(root)):
                    raise FileNotFoundError(f"--resume needs an existing training run with a checkpoint: {root}")
                out = root
                lock_training_directory(out)
                if (out / "training_cost.json").exists():
                    raise FileExistsError(f"Training already completed in {out}; start a new run instead")
                attempt = allocate_run_directory(out / "resume_runs")
                managed = False
            else:
                out = resolve_output_dir(root, exact=FLAGS.run_dir_exact)
                lock_training_directory(out)
                managed = FLAGS.run_dir_exact and (out / "manifest.json").is_file() and (out / "commands.sh").is_file()
                claim_run_directory(out, marker=".train-started", allowed=(
                    ".train.lock", ".omniglot-started", "commands.sh", "manifest.json",
                    "run_metadata.json", "data_metadata.json", "experiment.log", "run.log", "train.log",
                ) if managed else (".train.lock",))
                attempt = out
            FLAGS.train_log_dir = str(out)
            if not managed:
                write_commands_file(attempt, [sys.executable, "-m", "hypertor.train", *sys.argv[1:]])
                configure_experiment_logging(attempt / "experiment.log", method="HyperTor training",
                                             dataset=str(FLAGS.train_dataset), config=FLAGS.flag_values_dict())
            shared[0] = (str(out), None)
        except Exception as error:
            shared[0] = (None, str(error))
    if dist.is_initialized():
        dist.broadcast_object_list(shared, src=0)
    path, error = shared[0]
    if error:
        raise RuntimeError(error)
    FLAGS.train_log_dir = path
    logging.info("[RUN DIRECTORY] %s", path)


def main(argv):
    # The command-line parameters have been parsed by absl.
    if len(argv) > 1:
        del argv

    if FLAGS.use_ddp:
        util.setup_ddp(base_seed=FLAGS.experiment_seed)
    else:
        random.seed(FLAGS.experiment_seed)
        np.random.seed(FLAGS.experiment_seed)
        torch.manual_seed(FLAGS.experiment_seed)
    _prepare_training_run()
    if not FLAGS.use_ddp or dist.get_rank() == 0:
        logging.info(f"FLAGS: {FLAGS.flag_values_dict()}")

    gpus: str = FLAGS.gpus
    if gpus is None or gpus == "all":
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    elif gpus != "visible":
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    if FLAGS.require_cuda and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is required for this run, but no CUDA device is available"
        )
    util.print_gpu_detailed_info()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_start_time = time.perf_counter()

    model_training_seconds = train(
        train_config=make_train_config(),
        optimizer_config=make_optimizer_config(),
        dataset_config=make_dataset_config(),
        test_dataset_config=make_test_dataset_config(),
        model_config=make_layerwise_model_config(),
        variable_proto_config=make_variable_proto_config(),
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    if dist.is_initialized():
        dist.barrier()
    train_elapsed_seconds = time.perf_counter() - train_start_time
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    if rank == 0:
        gpu_count = world_size if torch.cuda.is_available() else 0
        training_cost = {
            "training_seconds": model_training_seconds,
            "training_hours": (model_training_seconds / 3600),
            "end_to_end_seconds": train_elapsed_seconds,
            "num_gpus": gpu_count,
            "training_gpu_hours": (model_training_seconds * gpu_count / 3600),
        }
        cost_path = os.path.join(
            FLAGS.train_log_dir,
            "training_cost.json",
        )
        with open(cost_path, "w") as f:
            json.dump(training_cost, f, indent=4)
        log_result({
            "method": "HyperTor training",
            "dataset": str(FLAGS.train_dataset),
            "train_log_dir": str(FLAGS.train_log_dir),
            "training_cost": training_cost,
        })


if __name__ == "__main__":
    app.run(main)
