"""Evaluation library."""

import copy
import functools
import dataclasses
import os
import time

from typing import Callable, Optional, Tuple

from absl import logging
import numpy as np
import torch

from hypertor.core import common
from hypertor.core import common_ht
from hypertor.core import layerwise
from hypertor.core import train_lib
from hypertor.core import util

# In some evaluation scenarios we may want to run multiple "CNN batches"
# for the same meta-training Transformer batch, which means that we have
# to fix Transformer batch and update it only occasionally.
#
# This is done in `make_train_samples` that returns:
# (a) cached Transformer samples (or original tensor if `same_batch` is False);
# (b) cached Transformer labels;
TrainSamples = Tuple[torch.Tensor, torch.Tensor]

# Type returned by `evaluate_dataset`:
# (a) a dictionary mapping a task number to a list of accuracies for all
#     batches;
# (b) a list of mean accuracies for all tasks.
Accuracies = Tuple[dict[int, list[float]], list[float]]


def count_model_parameters(
    model: layerwise.LayerwiseModel,
) -> dict[str, float]:
    """Count generator and effective target CNN parameters.

    Must be called after a complete episode forward.
    """
    generator_params = {}

    def collect(module):
        if module is not None:
            for p in module.parameters():
                generator_params[id(p)] = p.numel()

    collect(model.shared_feature_extractor)
    for module in model.modules():
        if isinstance(module, layerwise._Generator):
            collect(module)
    num_generator = sum(generator_params.values())

    # Effective VP-enhanced CNN parameters
    num_cnn = 0
    for layer in model.layers:
        if isinstance(layer, layerwise.ConvLayer):
            # Actual convolution weights after generation
            num_cnn += layer.kernel.numel()

            if layer.bias is not None:
                num_cnn += layer.bias.numel()

            # BatchNorm used during query inference
            bn = layer.bn_eval if model.separate_bn_variables else layer.bn
            if not layer.generate_bn:
                if bn.weight is not None:
                    num_cnn += bn.weight.numel()
                if bn.bias is not None:
                    num_cnn += bn.bias.numel()
            elif layer.add_trainable_weights:
                # Effective generated gamma and beta
                num_cnn += 2 * layer.output_dim
        elif isinstance(layer, layerwise.VariableProtoLayer):
            # Actual prototype vectors used for inference
            num_cnn += layer.used_prototype_vectors.numel()
        elif isinstance(layer, layerwise.ProtoLogitsLayer):
            # Prototype-to-class connections
            num_cnn += layer.last_linear_weight.numel()
        else:
            raise NotImplementedError(f"Unsupported layer: {type(layer).__name__}")

    return {
        "generator_params_M": num_generator / 1e6,
        "cnn_params_M": num_cnn / 1e6,
    }


@torch.no_grad()
def profile_dataset(
    batch_provider: Callable[[], "common_ht.DatasetSamples"],
    model: layerwise.LayerwiseModel,
    custom_labels: Optional[list[int]] = None,
    num_episodes: int = 100,
    warmup_episodes: int = 20,
) -> dict[str, float]:
    """Profile computational cost per episode."""

    if num_episodes <= 0 or warmup_episodes < 0:
        raise ValueError("Invalid profiling episode counts")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    use_cuda = device.type == "cuda"

    def synchronize():
        if use_cuda:
            torch.cuda.synchronize(device)

    weight_gen_times = []
    cnn_infer_times = []
    total_times = []
    peak_memories = []
    accuracies = []
    for episode in range(warmup_episodes + num_episodes):
        if custom_labels:
            np.random.shuffle(custom_labels)

        # Exclude cached dataset sampling and CPU->GPU transfer
        # from model-only latency.
        batch = batch_provider().to(device)
        synchronize()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        # Weight Generation
        t0 = time.perf_counter()
        generated_weights = model._train(
            inputs=batch.transformer_samples,
            labels=batch.transformer_labels,
            mask=batch.transformer_masks,
            mask_random_samples=False,
            enable_fe_dropout=False,
            only_shared_feature=False,
        )

        synchronize()
        t1 = time.perf_counter()
        # VP-enhanced CNN Inference
        predictions = model._evaluate(
            inputs=batch.cnn_samples,
            weight_blocks=generated_weights,
            training=True,
        )

        synchronize()
        t2 = time.perf_counter()
        peak_memory = (
            torch.cuda.max_memory_allocated(device) / 1e9 if use_cuda else float("nan")
        )

        # Record measured episodes
        if episode >= warmup_episodes:
            weight_gen_times.append((t1 - t0) * 1000)
            cnn_infer_times.append((t2 - t1) * 1000)
            total_times.append((t2 - t0) * 1000)
            accuracy = (
                (predictions.argmax(dim=-1) == batch.cnn_labels).float().mean().item()
            )
            accuracies.append(accuracy)
            if use_cuda:
                peak_memories.append(peak_memory)
        del generated_weights, predictions, batch

    # Actual model parameter counts
    results = count_model_parameters(model)
    results.update(
        {
            "weight_gen_ms": float(np.mean(weight_gen_times)),
            "weight_gen_std_ms": float(np.std(weight_gen_times)),
            "cnn_infer_ms": float(np.mean(cnn_infer_times)),
            "cnn_infer_std_ms": float(np.std(cnn_infer_times)),
            "model_total_ms": float(np.mean(total_times)),
            "model_total_std_ms": float(np.std(total_times)),
            "model_total_p95_ms": float(np.percentile(total_times, 95)),
            "peak_memory_GB": (
                float(np.max(peak_memories)) if peak_memories else float("nan")
            ),
            "accuracy": float(np.mean(accuracies)),
        }
    )

    return results


@dataclasses.dataclass
class EvaluationConfig:
    num_task_evals: int
    num_eval_batches: int


def wait_for_new_checkpoint(
    ckpt_dir: str,
    last_ckpt: Optional[str],
    sleep_seconds: int = 10,
) -> str:
    while True:
        newest = util.latest_checkpoint(ckpt_dir)

        if not newest:
            time.sleep(sleep_seconds)
            continue
        if newest != last_ckpt:
            return newest

        time.sleep(sleep_seconds)


def dataset_with_custom_labels(
    model_config: common_ht.LayerwiseModelConfig,
    dataset_config: common_ht.DatasetConfig,
) -> tuple[
    Callable[[], "common_ht.DatasetSamples"],
    Optional[list[int]],
]:
    """Returns a dataset with a controlled label set (should be reshuffled)."""
    custom_labels = copy.copy(dataset_config.use_label_subset)
    dataset_config = dataclasses.replace(
        dataset_config,
        use_label_subset=lambda: custom_labels,  # type:ignore
    )

    # ALL data
    numpy_arr = train_lib.make_numpy_array(
        data_config=dataset_config,
        batch_size=model_config.num_transformer_samples,
        flows_shape=model_config.flows_shape,
    )
    batch_provider = lambda: train_lib.make_dataset(
        numpy_arr=numpy_arr,
        model_config=model_config,
        data_config=dataset_config,
        shuffle_labels=False,
    )
    return batch_provider, custom_labels


@torch.no_grad()
def evaluate_dataset(
    custom_labels,
    batch_provider: Callable[[], "common_ht.DatasetSamples"],
    model: layerwise.LayerwiseModel,
    eval_config: EvaluationConfig,
) -> Accuracies:
    """Runs evaluation loop for a specific dataset."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    make_outputs_fn: Callable[
        [
            torch.Tensor,
            torch.Tensor,
            Optional[torch.Tensor],
            torch.Tensor,
            torch.Tensor,
        ],
        "common.ModelOutputs",
    ] = functools.partial(
        apply_layerwise_model,
        model=model,
    )

    test_accs = {}
    all_accs: list[float] = []

    for task_num in range(eval_config.num_task_evals):
        if custom_labels:
            np.random.shuffle(custom_labels)

        task_batch = batch_provider().to(device)
        cached_transformer_samples = task_batch.transformer_samples
        cached_transformer_labels = task_batch.transformer_labels
        cached_transformer_masks = task_batch.transformer_masks  # None

        accs: list[float] = []
        for ib in range(eval_config.num_eval_batches):
            if ib == 0:
                eval_batch = task_batch
            else:
                eval_batch = batch_provider().to(device)
            outputs: common.ModelOutputs = make_outputs_fn(
                transformer_samples=cached_transformer_samples,
                transformer_labels=cached_transformer_labels,
                transformer_masks=cached_transformer_masks,
                cnn_samples=eval_batch.cnn_samples,
                cnn_labels=eval_batch.cnn_labels,
            )  # type:ignore
            accs.append(outputs.accuracy.item())
            logging.info(
                f"[task_num {task_num}] > num_eval_batches: {ib} -> acc: {outputs.accuracy.item()}"
            )

        test_accs[task_num] = accs
        all_accs.append(float(np.mean(accs)))

    """
    {
        task_0: [acc_1, ..., acc_16],
        task_1: [acc_1, ..., acc_16],
        ...
    },
    [
        mean_task_0,
        mean_task_1,
        ...
    ]
    """
    return test_accs, all_accs


def apply_layerwise_model(
    model: layerwise.LayerwiseModel,
    transformer_samples: torch.Tensor,
    transformer_labels: torch.Tensor,
    transformer_masks: Optional[torch.Tensor],
    cnn_samples: torch.Tensor,
    cnn_labels: torch.Tensor,
) -> common.ModelOutputs:
    """Applies a layerwise model to a dataset."""
    predictions: torch.Tensor = model(
        transformer_samples,
        transformer_labels,
        cnn_samples,
        mask=transformer_masks,
    )

    pred_labels = predictions.argmax(dim=-1)
    accuracy = (pred_labels == cnn_labels).float().mean()

    return common.ModelOutputs(predictions=pred_labels, accuracy=accuracy)
