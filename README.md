# HyperTor

In this project, we propose a comprehensive framework that integrates multiple components for few-shot darknet (Tor) traffic classification.

<p align="center" style="background-color:white;">
  <img src="./img-hypertor.png" alt="Main Diagram" width="100%">
</p>

**1. Handshake-fingerprint-guided context retrieval.**
We develop a lightweight, training-free method for selecting candidate auxiliary connections using observable handshake characteristics. The retrieved flows provide unlabeled contextual tokens for task-conditioned weight generation without requiring precise session reconstruction or additional flow association models.

**2. TCP sequence driven data augmentation.**
We perform data augmentation by operating on TCP level sequential characteristics of network traffic. Specifically, we emulate the behavior of the [Nagle](https://www.rfc-editor.org/rfc/rfc896) algorithm to synthesize packet coalescence, duplication, and length perturbations. In addition, we simulate the effects of Retransmission Timeout (RTO) and Fast Retransmit (FR), introducing controlled packet shift and loss within flow to generate diversified yet protocol consistent augmented samples.

**3. Variable prototypes.**
We integrate adaptive prototype allocation with Transformer-based weight generation to accommodate differences in intra-class feature variability. This enables task-conditioned representations with class-dependent prototype capacity under limited labeled supervision.

**4. Transformer-Based Layerwise Hypernetwork.**
We design a hypernetwork that generates task-conditioned CNN parameters from a small labeled support set. Class-specific query tokens aggregate relevant support features through attention to generate class-specific weights, emulating the feature aggregation effect of a single MAML gradient step. The high-capacity Transformer handles much of the task-adaptation complexity, allowing the generated classifier to remain lightweight. The attention mechanism further supports the incorporation of unlabeled traffic into weight generation.

## Getting Started

```txt
   ┌───────────────────────────────┐
   │ (a) Generate a Few-Shot       │
   │     Episode (Support + Query) │
   └───────────────┬───────────────┘
                   │
          ┌────────┴──────────────┐
          ▼                       ▼
   ┌──────────────────┐  ┌─────────────────┐
   │ Extract Handshake│  │ Encode Labeled  │
   │ Fingerprints     │  │ Support Samples │
   └────────┬─────────┘  └─────────┬───────┘
            ▼                      │
   ┌─────────────────┐             │
   │ Fingerprint-    │             │
   │ Guided Retrieval│             │
   │ of Unlabeled    │             │
   │ Auxiliary Flows │             │
   └────────┬────────┘             │
            ▼                      ▼
   ┌─────────────────┐  ┌─────────────────┐
   │ Unlabeled       │  │ Labeled Support │
   │ Context Tokens  │  │ Tokens          │
   └────────┬────────┘  └──────────┬──────┘
            └──────────┬───────────┘
                       ▼
   ┌───────────────────────────────┐
   │ (b) Transformer-Based         │
   │     Hypernetwork              │
   │     Context-Aware Attention   │
   │     Generates CNN + VP + PL   │
   └───────────────┬───────────────┘
                   │
                   ▼
   ┌───────────────────────────────┐
   │ (c) Pass Query Samples through│
   │     Generated Target Model    │
   │     and Compute Query Loss    │
   └───────────────┬───────────────┘
                   │
                   ▼
   ┌───────────────────────────────┐
   │ Backpropagate to Update       │
   │ Transformer and VP            │
   │                               │
   │ Small-Batch PL Updates        │
   │ within the Push Cycle         │
   └───────────────────────────────┘
```

### Native DarkFlow PCAP extraction

For direct `.pcap`/`.pcapng` input, HyperTor uses the Rust DarkFlow submodule
(`data/darkflow`) through a local PyO3 extension named `darkflow_native`.
Install it into the **same Python environment** that runs training/evaluation:

```sh
git submodule update --init data/darkflow
# pyenv activate netmambaplus
# PYTHON="$(pyenv root)/versions/netmambaplus/bin/python" ./scripts/install_darkflow_binding.sh
poetry install
source $(poetry env -p)/bin/activate
./scripts/install_darkflow_binding.sh

poetry run python -c 'import darkflow_native as d; print(d.API_VERSION, d.FEATURE_NAMES)'
```

The submodule must contain the binding implementation (`python/Cargo.toml`).
The installer builds from that checkout using its pinned stable Rust toolchain.
No `bpf-linker`, nightly Rust, eBPF program or DarkFlow CLI invocation is needed
for this offline binding. If not using Poetry, set `PYTHON` to the absolute
path of your virtual environment's Python executable. Reinstall after updating
shared Rust decoder code.

PCAP jobs use `--pcap_backend=darkflow` by default. Select Scapy with
`--pcap_backend=scapy`. Both use one `cicflowmeter` flow contract: independent
per-capture bidirectional five-tuple generations. DarkFlow uses the native
FlowTable; Scapy implements matching lifecycle rules. The flow-mode CLI option
has been removed. Raw caches and derived views are versioned by backend;
rebuild caches and checkpoints generated by the previous partition rules.

When DarkFlow rejects a capture, `--pcap_fallback_backend=scapy` retries only
that PCAP. Missing or incompatible bindings fail explicitly. Tail-only
truncation is recovered by the native reader. File deduplication is opt-in.
Sequence models use the selected backend. Byte-only NetMamba always uses Scapy
and retains Python 3.10.13; no native binding is needed. NetMamba+ preparation
uses the selected sequence backend and Scapy byte replay of the same flow
ordinals. Install the native binding only in sequence-extraction environments
(CPython 3.11+); the NetMamba+ model environment does not need it.
Use `--pcap_idle_timeout=120 --pcap_active_timeout=600` to test shorter
lifetimes; the existing defaults (240/3600 seconds) are unchanged.
See [native PCAP cache integration](docs/darkflow-pcap-cache.md) for details.

### Running Examples

Folder `scripts` contains several training scripts for chosen datasets. They can be executed as follows:

```shell
poetry install --extras gpu --with metarocketc --with protonet
source $(poetry env info -p)/bin/activate
./scripts/darkflow_1shot.sh --data_numpy_dir=./data/to/cache --train_log_dir=./data/to/logs/torch
```

NOTE: The **evaluation** script `evaluate.py` can be executed **in parallel** to
evaluate produced checkpoints while the model is being trained.
The evaluation script accepts the same parameters as the training script.

For the SafeSurf2025/Tor and SC/TOR subsets, global class ID 4 (P2P) is
absent. Use the seven global IDs `0,1,2,3,5,6,7`; the task sampler maps
them to episode-local labels `0..6` without changing the global IDs stored
in the PCAP cache.

DDP Supports:

```sh
nohup torchrun --nproc_per_node=2 ./hypertor/train.py -- \
  --num_layerwise_features=8 --default_num_channels=8 \
  --samples_transformer=35 --samples_cnn=70 --num_labels=7 --learning_rate=0.02 \
  --train_steps=4000000 --steps_between_saves=1000 --lw_key_query_dim=1.0 \
  --lw_value_dim=1.0 --lw_inner_dim=1.0 --cnn_model_name='maxpool-4-layer' \
  --embedding_dim=32 --num_layers=3 --stride=1 --heads=2 \
  --shared_feature_extractor='3-layer-bn' --shared_input_dim=1 --shared_features_dim=32 \
  --shared_feature_extractor_padding=same --layerwise_generator=joint \
  --nolw_use_nonlinear_feature --lw_weight_allocation=output --nolw_generate_bias \
  --nolw_generate_bn --nouse_decoder --noadd_trainable_weights --flows_shape=3,32 \
  --balanced_batches --per_label_augmentation \
  --smooth_probability=0.0 --negate_probability=0.0 \
  --train_dataset='safesurf2025:0-3,5-7' \
  --test_dataset='safesurf2025:0-3,5-7' --eval_datasets='safesurf2025' \
  --num_task_evals=1024 --num_eval_batches=16 --eval_batch_size=210 \
  --shuffle_labels_seed=2026 \
  --test_smooth_probability=0.0 --test_negate_probability=0.0 \
  --data_numpy_dir=./data/safesurf2025/cache \
  --train_log_dir=./data/safesurf2025/logs/torch_ddp \
  --use_ddp \
  > safesurf2025_ddp.log 2>&1 &

echo $?
```
