"""Datatypes, classes and functions used across `ca_supp`."""

import functools
import dataclasses
import os
import time
import random
import re
from typing import cast, TYPE_CHECKING, Callable, Optional, Union

from absl import flags, logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from hypertor.core import util
from hypertor import common_flags
import hypertor.core.layerwise as layerwise
import hypertor.variable_proto.push as push
from hypertor.variable_proto.util import list_of_distances
from hypertor.core.evaluation_lib import apply_layerwise_model
from hypertor.core.metrics import class_balanced_accuracy, class_balanced_cross_entropy

if TYPE_CHECKING:
    from hypertor.core import common_ht
    from hypertor.variable_proto import common_vp
    from hypertor.core import common

FLAGS = flags.FLAGS
field = dataclasses.field


@dataclasses.dataclass
class TrainConfig:
    """Training configuration."""

    train_steps: int = 10000
    steps_between_saves: int = 1000
    small_summaries_every: int = 100
    large_summaries_every: int = 500
    monitor_test: bool = True
    validation_every: int = 0
    validation_episodes: int = 64
    validation_seed: int = 2028


@dataclasses.dataclass
class TrainState:
    """Model state."""

    model: Union["layerwise.LayerwiseModel", DDP]
    optimizer: torch.optim.Optimizer
    joint_optimizer: torch.optim.Optimizer
    warm_optimizer: torch.optim.Optimizer
    last_layer_optimizer: torch.optim.Optimizer
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler]
    joint_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler]
    global_step: int = 0

    # Variable prototype parameters
    vp_state: Optional["common_vp.VariableProtoState"] = None

    checkpoint_dir: str = "logs"
    checkpoint_suffix: str = "model"
    vp_pending_expansion: bool = False
    run_signature: Optional[str] = None
    episode_plan: Optional[dict] = None

    summary_writer: Optional[util.MultiFileWriter] = None
    small_summaries: dict[str, torch.Tensor] = field(default_factory=dict)
    large_summaries: dict[str, torch.Tensor] = field(default_factory=dict)

    def save(self):
        if FLAGS.use_ddp and dist.get_rank() != 0:
            return

        logging.info(f"Saving checkpoint at step {self.global_step}")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        if self.vp_state is not None:
            logging.info(f"With step_updated: {self.vp_state.step_updated}")
            pt_file_name = f"{self.checkpoint_suffix}-{self.global_step}-{self.vp_state.step_updated}.pt"
        else:
            pt_file_name = f"{self.checkpoint_suffix}-{self.global_step}.pt"

        # Clean up old `*.pt` files
        for file in os.listdir(self.checkpoint_dir):
            if not file.endswith(".pt"):
                continue

            # With step_updated
            match_vp = re.match(
                rf"{re.escape(self.checkpoint_suffix)}-(\d+)-(\d+)\.pt",
                file,
            )
            # Only global_step
            match_gs = re.match(
                rf"{re.escape(self.checkpoint_suffix)}-(\d+)\.pt",
                file,
            )

            if self.vp_state is not None and match_vp:
                _gs, _step_updated = map(int, match_vp.groups())
                if (
                    _gs < self.global_step
                    and _step_updated == self.vp_state.step_updated
                ):
                    os.remove(os.path.join(self.checkpoint_dir, file))
            elif self.vp_state is None and match_gs:
                _gs = int(match_gs.group(1))
                if _gs < self.global_step:
                    os.remove(os.path.join(self.checkpoint_dir, file))

        path = os.path.join(
            self.checkpoint_dir,
            pt_file_name,
        )
        unwrapped_model = util.unwrap_model(self.model)
        unwrapped_model = cast("layerwise.LayerwiseModel", unwrapped_model)
        vp_data = {}
        if self.vp_state is not None:
            vp_data = {
                # Variable prototype status
                "step_updated": self.vp_state.step_updated,
                "prototype_shape": self.vp_state.prototype_shape,
                "prototype_class_identity": self.vp_state.prototype_class_identity.cpu(),
                "prototype_ids_per_class": self.vp_state.prototype_ids_per_class,
                "vp_pending_expansion": self.vp_pending_expansion,
            }

        torch.save(
            {
                # Machines without a GPU can still use `torch.load` to load it
                # No reliance on CUDA version
                "model": {
                    k: v.detach().cpu() for k, v in unwrapped_model.state_dict().items()
                },
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict()
                if self.scheduler is not None
                else None,
                "global_step": self.global_step,
                "run_signature": self.run_signature,
                "episode_plan": self.episode_plan,
                **vp_data,
            },
            path,
        )

    def load_expanded_model(self, old):
        """Keep unchanged parameters and the old prefix of enlarged tensors.

        The new prototype slots keep their fresh initialization. Optimizer
        moments are reset because the parameter topology changed.
        """
        new = self.model.state_dict()
        for name, dst in new.items():
            src = old.get(name)
            if src is None:
                continue
            if src.shape == dst.shape:
                new[name] = src
            elif src.ndim == dst.ndim and all(
                a <= b for a, b in zip(src.shape, dst.shape)
            ):
                dst = dst.clone()
                dst[tuple(slice(0, n) for n in src.shape)] = src
                new[name] = dst
        self.model.load_state_dict(new, strict=True)

    def load_latest(self) -> tuple[bool, str]:
        ckpt_path = util.latest_checkpoint(self.checkpoint_dir)
        if not ckpt_path:
            return False, str(ckpt_path)

        data = torch.load(ckpt_path, map_location="cpu")

        assert not isinstance(self.model, DDP)
        if (
            self.run_signature is not None
            and data.get("run_signature") != self.run_signature
        ):
            raise RuntimeError(
                "Incompatible training checkpoint; use a fresh directory"
            )
        if data.get("vp_pending_expansion"):
            self.load_expanded_model(data["model"])
            self.global_step = 0
            return True, str(ckpt_path)

        self.model.load_state_dict(data["model"], strict=self.run_signature is not None)
        self.optimizer.load_state_dict(data["optimizer"])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(data["scheduler"])
        self.global_step = int(data.get("global_step", 0))

        # Restore the states of variable prototype
        if self.vp_state is not None:
            self.vp_state.step_updated = int(data.get("step_updated", 0))
            self.vp_state.prototype_shape = tuple(
                data.get(
                    "prototype_shape",
                    (0, 0, 0, 0),
                )
            )
            self.vp_state.prototype_class_identity = data.get(
                "prototype_class_identity",
                torch.zeros(0, 0),
            )
            self.vp_state.prototype_ids_per_class = data.get(
                "prototype_ids_per_class",
                {},
            )

        return True, str(ckpt_path)


@dataclasses.dataclass
class OptimizerConfig:
    """Optimizer configuration."""

    learning_rate: float = 1e-3
    learning_momentum: float = 0.9
    lr_decay_steps: int = 10000
    lr_decay_rate: float = 1.0

    push_warmup_steps: int = 7000
    optimizer: str = "adamw"


@dataclasses.dataclass
class ModelOutputs:
    """Model outputs."""

    predictions: torch.Tensor
    accuracy: torch.Tensor
    labels: Optional[torch.Tensor] = None
    test_accuracy: Optional[torch.Tensor] = None


def _make_warmup_loss(
    loss_heads: list[torch.Tensor],
    loss_prediction: torch.Tensor,
    global_step: int,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Uses head losses to build aggregate loss cycling through them.

    Assume there are:
       1) Multiple intermediate heads (loss_heads)
       2) One final head (loss_prediction)
       3) A global training step (global_step)

    The goal is:
       1) Early training phase: Mainly rely on shallow/early heads.
       2) Mid-training phase: Transition supervision linearly between adjacent heads.
       3) Late training phase: Only the final head remains active.

    At any moment:
       1) At most, only two heads are "active."
       2) Weights are defined by a triangular function that changes linearly.
          ▲ 1
          |
          |      /\\
          |     /  \\
          |____/____\\______ step
               center

    ---

    e.g.:
       1) Given:
          - warmup_steps = 9000
          - num_heads = 3

       2) Then:
          - steps_per_stage = warmup_steps / num_heads = 3000

       3) This means:
          - Head 0: centered at step = 0
          - Head 1: centered at step = 3000
          - Head 2: centered at step = 6000

       4) Finally, the last head starts to take over completely from step = 9000.
    """
    num_heads = len(loss_heads)
    assert FLAGS.warmup_steps > 0
    # The warmup time length corresponding to each head
    steps_per_stage = FLAGS.warmup_steps / num_heads
    loss = torch.tensor(0.0, device=loss_prediction.device)
    weights = []

    _torch_ref = loss_heads[0]
    global_step_t = torch.tensor(
        global_step,
        device=_torch_ref.device,
        dtype=_torch_ref.dtype,
    )
    steps_per_stage_t = torch.tensor(
        steps_per_stage,
        device=_torch_ref.device,
        dtype=_torch_ref.dtype,
    )

    # The following code ends up returning just the true model head loss
    # after `global_step` reaches `warmup_steps`.

    for stage, head_loss in enumerate(loss_heads):
        target_steps = stage * steps_per_stage_t
        norm_step_dist = torch.abs(global_step_t - target_steps) / steps_per_stage_t
        # This weight starts at 0 and peaks reaching 1 at `target_steps`. It then
        # decays linearly to 0 and stays 0.
        # weight = max(0, 1-norm_step_dist)
        weight = torch.clamp(1.0 - norm_step_dist, min=0.0)
        weights.append(weight)
        loss += weight * head_loss

    """Weight for the actual objective linearly grows after the final layer head
    peaks and then stays equal to 1.

    1) When `global_step < target_steps-steps_per_stage`:
       - norm_step_dist<0 → relu → 0

    2) When `target_steps-steps_per_stage <= global_step <= target_steps`:
       - weight increases linearly from 0 → 1

    3) When `global_step >= target_steps`:
       - weight=1
    """
    target_steps = num_heads * steps_per_stage_t
    norm_step_dist = 1.0 + (global_step_t - target_steps) / steps_per_stage_t
    norm_step_dist = torch.relu(norm_step_dist)
    weight = torch.clamp(norm_step_dist, max=1.0)
    weights.append(weight)
    loss += weight * loss_prediction

    return loss, weights


def _make_loss(
    labels: torch.Tensor,  # [B,]
    predictions: torch.Tensor,  # [B, num_classes]
    heads: list[torch.Tensor],  # list[(B, num_classes)]
    global_step: int,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Makes a full loss including head 'warmup' losses."""
    losses: list[torch.Tensor] = []

    for head in heads + [predictions]:
        head_loss = class_balanced_cross_entropy(
            head,
            labels,
            label_smoothing=label_smoothing,
        )
        losses.append(head_loss)

    if len(losses) == 1:
        return losses[0], losses, [torch.tensor(1.0, device=losses[0].device)]

    loss, warmup_weights = _make_warmup_loss(losses[:-1], losses[-1], global_step)
    return loss, losses, warmup_weights


def _calculate_loss(
    model_config: "common_ht.LayerwiseModelConfig",
    variable_proto_config: "common_vp.ProtoTrainConfig",
    state: TrainState,
    current_batch: "common_ht.DatasetSamples",
    unwrapped_model: "layerwise.LayerwiseModel",
    predictions: torch.Tensor,
    add_scalar_ddp: Callable[[str, torch.Tensor], None],
) -> tuple[torch.Tensor, dict]:
    heads = []
    if model_config.train_heads:
        outputs = unwrapped_model.layer_outputs.values()
        # layer_outputs[layer.name] => (inputs, head)
        heads = [output[1] for output in outputs if output[1] is not None]

    labels = current_batch.cnn_labels.long()
    # Train accuracy
    pred_labels = torch.argmax(predictions, dim=-1)  # (B,)

    num_classes = predictions.size(-1)

    def _per_class_acc(pred, labels, num_classes):
        acc_dict = {}
        for c in range(num_classes):
            mask = labels == c
            total = mask.sum()

            if total == 0:
                acc = torch.tensor(0.0, device=labels.device)
            else:
                correct = (pred[mask] == c).sum()
                acc = correct.float() / total.float()

            acc_dict[c] = acc

        return acc_dict

    acc_dict = _per_class_acc(pred_labels, labels, num_classes)

    def _acc(pred):
        accuracy = (pred == current_batch.cnn_labels).float().sum()
        return accuracy / current_batch.cnn_labels.numel()

    # Per-class K/Q can differ when the PCAP pool is small. Report and optimize
    # each class equally rather than allowing large-Q classes to dominate.
    accuracy = class_balanced_accuracy(pred_labels, labels)
    micro_accuracy = _acc(pred_labels)
    head_preds = [torch.argmax(head, dim=-1) for head in heads]
    head_accs = [class_balanced_accuracy(pred, labels) for pred in head_preds]
    state.small_summaries["accuracy/accuracy"] = accuracy
    state.small_summaries["accuracy/micro_accuracy"] = micro_accuracy

    total_loss, _, warmup_weights = _make_loss(
        labels,
        predictions,
        heads,
        state.global_step,
    )
    add_scalar_ddp("loss/ce", total_loss)

    reg_losses = unwrapped_model.regularization_loss()
    if reg_losses:
        add_scalar_ddp("loss/regularization", reg_losses)
        total_loss += reg_losses

    shared_head_loss, shared_head_acc = unwrapped_model.shared_head_outputs.values()
    if shared_head_loss is not None and model_config.shared_head_weight > 0.0:
        weighted_head_loss = shared_head_loss * model_config.shared_head_weight
        total_loss += weighted_head_loss

        add_scalar_ddp("loss/shared_head_loss", shared_head_loss)
        add_scalar_ddp("loss/weighted_shared_head_loss", weighted_head_loss)

    for head_id, acc in enumerate(head_accs):
        add_scalar_ddp(f"accuracy/head-{head_id + 1}", acc)
    for head_id, warmup_weight in enumerate(warmup_weights[:-1]):
        add_scalar_ddp(f"warmup_weights/head-{head_id + 1}", warmup_weight)
    if heads:
        add_scalar_ddp("warmup_weights/main", warmup_weights[-1])

    if shared_head_acc is not None and model_config.shared_head_weight > 0.0:
        add_scalar_ddp("accuracy/shared_head_accuracy", shared_head_acc[-1])

    # Variable prototype
    if model_config.use_variable_proto:
        p_layer = unwrapped_model.layers[-2]
        assert isinstance(p_layer, layerwise.VariableProtoLayer)
        last_layer = unwrapped_model.layers[-1]
        assert isinstance(last_layer, layerwise.ProtoLogitsLayer)
        assert last_layer.last_linear_weight is not None
        min_distances = p_layer.min_distances
        assert min_distances is not None
        p_vectors = p_layer.used_prototype_vectors
        assert p_vectors is not None
        p_class_identity = p_layer.prototype_class_identity
        assert p_class_identity is not None
        coefs = variable_proto_config

        if model_config.use_class_specific:
            # The maximum difference per pixel is 1 (feature map normalized)
            # There are a total of C×H×W positions
            max_dist = (
                p_layer.prototype_shape[1]
                * p_layer.prototype_shape[2]
                * p_layer.prototype_shape[3]
            )

            # Calculate cluster cost
            # (batch_size, num_prototypes)
            p_of_correct_class = torch.t(
                # prototype_class_identity -> (num_prototypes, num_classes)
                # pred_labels -> (batch_size,)
                #       ↓
                # (num_prototypes, batch_size)
                p_layer.prototype_class_identity[:, current_batch.cnn_labels.cpu()]
            ).to(min_distances.device)
            # The larger the score in the similarity style, the better,
            # so the distance must be reversed
            inverted_distances, _ = torch.max(
                (max_dist - min_distances) * p_of_correct_class,
                dim=1,
            )
            cluster_cost = torch.mean(max_dist - inverted_distances)
            add_scalar_ddp("loss/cluster_cost", cluster_cost)

            # Calculate separation cost
            p_of_wrong_class = 1 - p_of_correct_class
            inverted_dists_to_nontarget_p, _ = torch.max(
                (max_dist - min_distances) * p_of_wrong_class,
                dim=1,
            )
            separation_cost = torch.mean(max_dist - inverted_dists_to_nontarget_p)
            add_scalar_ddp("loss/separation_cost", separation_cost)

            # Calculate avg cluster cost
            avg_separation_cost = torch.sum(
                min_distances * p_of_wrong_class, dim=1
            ) / torch.sum(p_of_wrong_class, dim=1)
            avg_separation_cost = torch.mean(avg_separation_cost)
            # Larger → The sample as a whole deviates from error prototypes → Good
            # Smaller → Closer to error prototypes → Bad
            add_scalar_ddp("loss/avg_separation_cost", avg_separation_cost)

            # Prototypes L2 regularization
            l21 = p_vectors.norm(p=2)
            add_scalar_ddp("loss/l21", l21)

            # Regularization
            if model_config.use_l_mask:
                # Punish the connections of the prototype to **incorrect** categories by using L2 regularization to make the cross-category connections -> 0
                # Preserve the connections of the prototype to **correct** categories (without punishing)
                #
                # p_class_identity -> [num_prototypes, num_classes] -> [num_classes, num_prototypes]
                l2_mask = 1 - torch.t(p_class_identity).to(min_distances.device)
                # last_linear_weight -> [num_prototypes, num_classes] -> [num_classes, num_prototypes]
                l22 = (last_layer.last_linear_weight.t() * l2_mask).norm(p=2)
            else:
                l22 = last_layer.last_linear_weight.t().norm(p=2)
            add_scalar_ddp("loss/l22", l22)

            if coefs is not None:
                total_loss = (
                    float(coefs.coef_cross_entropy) * total_loss
                    # The smaller the `cluster_cost`, the better the intra-class clustering
                    + float(coefs.coef_cluster_cost) * cluster_cost
                    # The bigger the better
                    # `coef_separation_cost` is negative
                    + float(coefs.coef_separation_cost) * separation_cost
                    # Prevent prototype value explosion, promoting smoother and more compact prototypes;
                    # the smaller, the better.
                    + float(coefs.coef_reg_protos) * l21
                    # Penalty for the connection between prototypes and error categories
                    # Encourage prototypes to have strong connections only to their own category, while connections to other categories approach zero
                    # The smaller, the better
                    + float(coefs.coef_reg_last) * l22
                )
            else:
                total_loss = (
                    total_loss
                    + 0.8 * cluster_cost
                    - 0.08 * separation_cost
                    + 1e-3 * l21
                    + 1e-4 * l22
                )
        else:
            min_distance, _ = torch.min(min_distances, dim=1)
            cluster_cost = torch.mean(min_distance)
            l21 = p_vectors.norm(p=2)
            l22 = last_layer.last_linear_weight.t().norm(p=2)

            add_scalar_ddp("loss/cluster_cost", cluster_cost)
            add_scalar_ddp("loss/l21", l21)
            add_scalar_ddp("loss/l22", l22)
            if coefs is not None:
                total_loss = (
                    float(coefs.coef_cross_entropy) * total_loss
                    + float(coefs.coef_cluster_cost) * cluster_cost
                    + float(coefs.coef_reg_protos) * l21
                    + float(coefs.coef_reg_last) * l22
                )
            else:
                total_loss = total_loss + 0.8 * cluster_cost + 1e-3 * l21 + 1e-4 * l22

        assert p_layer.cached_prototype_vectors is not None
        cached_p = p_layer.cached_prototype_vectors.view(
            p_layer.num_prototypes, -1
        ).cpu()
        with torch.no_grad():
            p_pair_dist = list_of_distances(cached_p, cached_p)
            p_avg_pair_dist = p_pair_dist[
                ~torch.eye(p_pair_dist.size(0), dtype=torch.bool)
            ].mean()
            # Large distances → prototypes are well separated
            # Small distances → prototypes collapse / become redundant
            add_scalar_ddp("loss/p_avg_pair_dist", p_avg_pair_dist)

    state.small_summaries["loss/total_loss"] = total_loss
    return total_loss, acc_dict


def _validate_and_save(state, model, provider, config, device, total_step):
    py, np_state = random.getstate(), np.random.get_state()
    modes = [(m, m.training) for m in model.modules()]
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            random.seed(config.validation_seed)
            np.random.seed(config.validation_seed)
            torch.random.default_generator.manual_seed(config.validation_seed)
            model.eval()
            scores = []
            for _ in range(config.validation_episodes):
                b = provider().to(device)
                scores.append(
                    apply_layerwise_model(
                        model,
                        b.transformer_samples,
                        b.transformer_labels,
                        b.transformer_masks,
                        b.cnn_samples,
                        b.cnn_labels,
                    ).accuracy.item()
                )
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        for m, mode in modes:
            m.training = mode

    score = float(np.mean(scores))
    if not np.isfinite(score):
        raise FloatingPointError("Non-finite validation accuracy")
    path = os.path.join(state.checkpoint_dir, "best_validation.pt")
    old = torch.load(path, map_location="cpu") if os.path.isfile(path) else None
    if old is not None and old.get("run_signature") != state.run_signature:
        raise RuntimeError(
            "Stale validation checkpoint; use a fresh training directory"
        )
    if old is None or score > old["validation_accuracy"]:
        vp = state.vp_state
        payload = dict(
            model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            global_step=state.global_step,
            validation_accuracy=score,
            validation_total_step=total_step,
            validation_seed=config.validation_seed,
            run_signature=state.run_signature,
            episode_plan=state.episode_plan,
        )
        if vp is not None:
            payload.update(
                step_updated=vp.step_updated,
                prototype_shape=vp.prototype_shape,
                prototype_class_identity=vp.prototype_class_identity.cpu(),
                prototype_ids_per_class=vp.prototype_ids_per_class,
                vp_pending_expansion=False,
            )
        os.makedirs(state.checkpoint_dir, exist_ok=True)
        torch.save(payload, path + ".tmp")
        os.replace(path + ".tmp", path)

    logging.info("validation step=%d accuracy=%.4f", total_step, score)
    return score


def train(
    train_config: TrainConfig,
    model_config: "common_ht.LayerwiseModelConfig",
    variable_proto_config: "common_vp.ProtoTrainConfig",
    default_optimizer_config: "common.OptimizerConfig",
    state: TrainState,
    batch_provider: tuple[
        Callable[[], "common_ht.DatasetSamples"],
        Callable[[], "common_ht.DatasetSamples"],
    ],
) -> tuple[
    bool,
    int,
    Optional[tuple[int, int, int, int]],
    Optional[torch.Tensor],
    Optional[dict[int, list[int]]],
]:
    """Train loop.

    Args:
       train_config: Contains train_steps, steps_between_saves, small/large summary freqs
       state: TrainState (holds model/optimizer/step/etc.)
       batch_provider: Callable that returns a dict containing the inputs needed.
          Example return value for layerwise model:
            {
              "support_samples": Tensor(Bs, C, H, W),
              "support_labels": Tensor(Bs,),
              "query_samples": Tensor(Bq, C, H, W),
              "query_labels": Tensor(Bq,),
                ...
            }
    """
    assert state.summary_writer is not None, (
        "Must run `common.init_training(state)` before start training!"
    )

    local_rank = None
    global_rank = None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if FLAGS.use_ddp:
        local_rank = int(os.environ["LOCAL_RANK"])
        global_rank = dist.get_rank()
        device = torch.device(
            f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
        )
    state.model = state.model.to(device)
    if not FLAGS.use_ddp or global_rank == 0:
        for name, param in state.model.named_parameters():
            logging.info(f"{name}, device: {param.device}, grad: {param.grad is None}")
    state.model.dataset.to(device)
    # Restore optimizer moments after moving the model to the target device.
    opt_state = state.optimizer.state_dict()
    sched_state = state.scheduler.state_dict() if state.scheduler is not None else None
    state.optimizer, state.scheduler = util.make_optimizer(
        train_config,
        default_optimizer_config,
        state.model,
    )
    state.optimizer.load_state_dict(opt_state)
    if sched_state is not None:
        state.scheduler.load_state_dict(sched_state)
    if (
        state.vp_state is not None
        and state.global_step == 0
        and state.vp_state.step_updated
    ):
        # A rebuilt VP model uses fresh moments but retains the global LR progress.
        epoch = state.vp_state.step_updated
        state.scheduler.last_epoch = epoch
        lrs = [
            base * fn(epoch)
            for base, fn in zip(state.scheduler.base_lrs, state.scheduler.lr_lambdas)
        ]
        for group, lr in zip(state.optimizer.param_groups, lrs):
            group["lr"] = lr
        state.scheduler._last_lr = lrs

    # DDP
    if FLAGS.use_ddp:
        # torch.autograd.set_detect_anomaly(True)
        """
        When `find_unused_parameters=True`, DDP will, after each forward-backward pass:

        * Check all the model parameters to determine which ones did not receive gradients.
        * Only synchronize the parameters that have gradients, skipping those that were not used.

        This checking operation adds extra overhead for every step. Although the cost is small,
        in large models with multiple GPUs, it can accumulate and result in noticeable performance loss.
        """
        state.model = DDP(
            state.model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,  # Speed up
        )
        # DDP wraps the same Parameter objects; preserve optimizer moments and LR.

    start_step = state.global_step
    step_updated = 0
    if model_config.use_variable_proto:
        assert state.vp_state is not None
        step_updated = state.vp_state.step_updated
    update_kurt = False
    p_shape = None
    p_class_identity = None
    p_ids_per_class = None

    starting_time = time.time()
    while state.global_step < train_config.train_steps - step_updated:
        if state.vp_state is not None:
            writer_name = f"train-{step_updated}"
        else:
            writer_name = "train"
        add_scalar = functools.partial(
            state.summary_writer.add_scalar,
            global_step=state.global_step,
            writer_name=writer_name,
        )
        add_scalar_ddp = functools.partial(
            util.add_scalar_ddp,
            add_scalar_fn=add_scalar,
        )
        add_scalars_ddp = functools.partial(
            util.add_scalars_ddp,
            add_scalar_fn=add_scalar,
        )

        train_batch = batch_provider[0]()
        test_batch = batch_provider[1]() if train_config.monitor_test else None

        train_batch.to(device)
        if test_batch is not None:
            test_batch.to(device)

        unwrapped_model = util.unwrap_model(state.model)
        unwrapped_model = cast("layerwise.LayerwiseModel", unwrapped_model)
        state.model.train()

        if common_flags.PRETRAIN_SHARED_FEATURE.value:
            _ = state.model(
                train_batch.transformer_samples,
                train_batch.transformer_labels,
                mask=train_batch.transformer_masks,
                mask_random_samples=True,
                enable_fe_dropout=True,
                only_shared_feature=True,
            )
            shared_head_loss, shared_head_acc = (
                unwrapped_model.shared_head_outputs.values()
            )
            assert shared_head_loss is not None and shared_head_acc is not None
            total_loss = shared_head_loss

            state.small_summaries["loss/shared_head_loss"] = shared_head_loss
            state.small_summaries["accuracy/shared_head_accuracy"] = shared_head_acc
        else:
            if model_config.use_variable_proto:
                if (
                    state.global_step + step_updated
                    >= variable_proto_config.push_warmup_steps
                ):
                    unwrapped_model.joint()
                else:
                    unwrapped_model.warm()

            predictions = state.model(
                train_batch.transformer_samples,
                train_batch.transformer_labels,
                train_batch.cnn_samples,
                mask=train_batch.transformer_masks,
                mask_random_samples=True,
                enable_fe_dropout=True,
                deterministic_inference=True,
            )
            total_loss, acc_dict = _calculate_loss(
                model_config,
                variable_proto_config,
                state,
                train_batch,
                unwrapped_model,
                predictions,
                add_scalar_ddp,
            )
            if (state.global_step - start_step) % 100 == 1 and (
                not FLAGS.use_ddp or global_rank == 0
            ):
                per_class_acc_msg = " | ".join(
                    [f"class_{k}: {v.item():.4f}" for k, v in acc_dict.items()]
                )
                logging.info(
                    f"{util.get_ddp_msg()} per_class_acc: {per_class_acc_msg}\n"
                )

        # if not model_config.use_variable_proto:
        state.optimizer.zero_grad()
        total_loss.backward()

        """
        # Use this ONLY when debugging the model!!!
        for name, p in unwrapped_model.named_parameters():
            if p.requires_grad and p.grad is None:
                logging.info(
                    f"{util.get_ddp_msg()}NO GRAD: {name}"
                )
            if p.device.type != "cuda":
                logging.info(
                    f"{util.get_ddp_msg()}[PARAM NOT CUDA] {name} -> {p.device}"
                )
            if p.grad is not None and p.grad.device.type != "cuda":
                logging.info(
                    f"{util.get_ddp_msg()}[GRAD NOT CUDA] {name} -> {p.grad.device}"
                )
        """
        state.optimizer.step()
        assert state.scheduler is not None
        state.scheduler.step()

        state.global_step += 1  # completed main optimizer updates in this stage
        total_step = step_updated + state.global_step
        # Push on the global schedule, not a reset local step after expansion.
        if model_config.use_variable_proto:
            if (
                total_step >= variable_proto_config.push_start
                and total_step < train_config.train_steps
                and total_step % variable_proto_config.push_freq == 0
            ):
                # Refresh cached query distances after the optimizer update.
                unwrapped_model.joint()
                state.model.eval()
                with torch.no_grad():
                    state.model(
                        train_batch.transformer_samples,
                        train_batch.transformer_labels,
                        train_batch.cnn_samples,
                        mask=train_batch.transformer_masks,
                        deterministic_inference=False,
                    )

                assert state.vp_state is not None
                (
                    update_kurt,
                    p_shape,
                    p_class_identity,
                    p_ids_per_class,
                ) = push.push_prototypes(
                    variable_proto_config,
                    train_batch,
                    model_ddp=state.model,
                    prototype_layer_stride=1,
                    root_dir_for_saving_prototypes=os.path.join(
                        state.checkpoint_dir, "prototypes"
                    ),
                    epoch_number=step_updated + state.global_step,
                    prototype_img_filename_prefix="prototype-img",
                    prototype_self_act_filename_prefix="prototype-self-act",
                    proto_bound_boxes_filename_prefix="bb",
                    save_prototype_class_identity=True,
                    percentile=99,
                )

                if update_kurt:
                    step_updated += state.global_step

                    assert state.vp_state is not None
                    assert p_shape is not None
                    assert p_class_identity is not None
                    assert p_ids_per_class is not None
                    state.vp_state.step_updated = step_updated
                    state.vp_state.prototype_shape = p_shape
                    state.vp_state.prototype_class_identity = p_class_identity
                    state.vp_state.prototype_ids_per_class = p_ids_per_class

                    state.vp_pending_expansion = True
                    state.global_step = 0
                    state.save()
                    break

                # Last logits layer only fully connected training after push
                p_layer = unwrapped_model.layers[-2]
                assert isinstance(p_layer, layerwise.VariableProtoLayer)
                last_layer = unwrapped_model.layers[-1]
                assert isinstance(last_layer, layerwise.ProtoLogitsLayer)
                assert last_layer.last_linear_weight is not None
                if p_layer.prototype_activation_func != "linear":
                    unwrapped_model.last_only()
                    previous_grad = [
                        (p, p.requires_grad) for p in unwrapped_model.parameters()
                    ]
                    for p, _ in previous_grad:
                        p.requires_grad_(False)
                    for p in last_layer.generator.parameters():
                        p.requires_grad_(True)

                    for i in range(1, variable_proto_config.push_last_steps + 1):
                        logging.info(f"Last Only Iteration: {i}")
                        lastp_batch = batch_provider[0]()
                        lastp_batch.to(device)

                        lastp_predictions = state.model(
                            lastp_batch.transformer_samples,
                            lastp_batch.transformer_labels,
                            lastp_batch.cnn_samples,
                            mask=lastp_batch.transformer_masks,
                            mask_random_samples=True,
                            enable_fe_dropout=True,
                            deterministic_inference=False,
                        )
                        lastp_total_loss, lastp_acc_dict = _calculate_loss(
                            model_config,
                            variable_proto_config,
                            state,
                            lastp_batch,
                            unwrapped_model,
                            lastp_predictions,
                            add_scalar_ddp,
                        )
                        if (state.global_step - start_step) % 100 == 1 and (
                            not FLAGS.use_ddp or global_rank == 0
                        ):
                            lastp_per_class_acc_msg = " | ".join(
                                [
                                    f"class_{k}: {v.item():.4f}"
                                    for k, v in lastp_acc_dict.items()
                                ]
                            )
                            logging.info(
                                f"{util.get_ddp_msg()} lastp_per_class_acc: {lastp_per_class_acc_msg}\n"
                            )

                        state.optimizer.zero_grad()
                        lastp_total_loss.backward()
                        state.optimizer.step()
                    for p, requires_grad in previous_grad:
                        p.requires_grad_(requires_grad)

        # Test always uses the final joint architecture, not the push-only stage.
        if model_config.use_variable_proto:
            unwrapped_model.joint()
        if (
            train_config.validation_every
            and not common_flags.PRETRAIN_SHARED_FEATURE.value
            and (
                total_step == 1
                or total_step % train_config.validation_every == 0
                or total_step == train_config.train_steps
            )
        ):
            if not FLAGS.use_ddp or global_rank == 0:
                score = _validate_and_save(
                    state,
                    unwrapped_model,
                    batch_provider[1],
                    train_config,
                    device,
                    total_step,
                )
                state.summary_writer.add_scalar(
                    "accuracy/validation_accuracy",
                    score,
                    global_step=total_step,
                    writer_name="validation",
                )
            if FLAGS.use_ddp:
                dist.barrier()
        # Never inspect held-out evaluation accuracy during paper training.
        if test_batch is not None and not common_flags.PRETRAIN_SHARED_FEATURE.value:
            state.model.eval()
            with torch.no_grad():
                test_predictions = state.model(
                    test_batch.transformer_samples,
                    test_batch.transformer_labels,
                    test_batch.cnn_samples,
                    mask=test_batch.transformer_masks,
                    deterministic_inference=False,
                )
            test_pred_labels = torch.argmax(test_predictions, dim=-1)
            test_accuracy = class_balanced_accuracy(
                test_pred_labels, test_batch.cnn_labels
            )
            state.small_summaries["accuracy/test_accuracy"] = test_accuracy

        if (state.global_step - start_step) % 100 == 1 and (
            not FLAGS.use_ddp or global_rank == 0
        ):
            logging.info(
                f"{util.get_ddp_msg()}"
                f"Step: {state.global_step}, "
                f"Time Per Step: {(time.time() - starting_time) / (state.global_step - start_step)}, "
                f"Push Step Updated: {step_updated}"
            )

        if (
            train_config.steps_between_saves > 0
            and state.global_step % train_config.steps_between_saves == 0
        ):
            if not update_kurt:
                state.save()

        if state.global_step % train_config.small_summaries_every == 0:
            add_scalars_ddp(state.small_summaries)
        if state.global_step % train_config.large_summaries_every == 0:
            add_scalars_ddp(state.large_summaries)

    if not update_kurt:
        # Final save
        state.save()

    return (
        update_kurt,
        step_updated,
        p_shape,
        p_class_identity,
        p_ids_per_class,
    )


def init_training(state: TrainState, updating_vp: bool = False) -> bool:
    """Initializes the training loop by creating writer if needed
    and try restoring latest checkpoint.

    Returns:
       `True` if checkpoint was found and `False` otherwise.
    """
    if state.summary_writer is None:
        state.summary_writer = util.MultiFileWriter(state.checkpoint_dir)

    if updating_vp:
        # Load the pending transition checkpoint into the expanded topology.
        restored, _ = state.load_latest()
        if not restored:
            raise RuntimeError("Missing VP expansion checkpoint")
        return True

    restored, ckpt_path = state.load_latest()
    if not restored:
        logging.info(f"{util.get_ddp_msg()}No checkpoint found.")
    else:
        logging.info(
            f"{util.get_ddp_msg()}Restored from {ckpt_path}, step {state.global_step}"
        )
    return restored
