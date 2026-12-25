# Standard supervised baselines (without few-shot)

This directory adds a **non-few-shot** training/evaluation path for the three
models already included in this checkout:

| Method | Training path | Input representation | Initialization |
|---|---|---|---|
| LEXNet | `lexnet_supervised.py` | LEXNet native signed packet-size/direction sequence | random initialization |
| NetMamba | upstream `NetMamba/src/fine-tune.py` | 1600 native packet bytes reshaped to 40×40 grayscale | pretrained `pre-train.pth` |
| NetMamba+ | upstream `NetMambaPlus/src/fine-tune.py` | native bytes + signed packet-size sequence + IAT sequence | pretrained `fuse3_mamba_pretrain.pth` |

None of the three runs uses K-shot Support/Query episodes, episodic evaluation,
or test-time adaptation. NetMamba and NetMamba+ use their upstream supervised
fine-tuning entry points. LEXNet uses the repository's native LEXNet model,
loss, prototype push, and source-training components, but evaluates on ordinary
labeled splits.

## Split protocol

The outer split is performed at the original HyperTor flow level, per class.
With the defaults:

- outer Train pool: 80% of selected flows
- Validation: 10% of all selected flows, split from the outer Train pool
- Test: 20% of selected flows, held out until the best Validation checkpoint is selected

The resulting split is approximately **70% Train / 10% Validation / 20% Test**.
`TRAIN_FRACTION=0.8` and `VAL_FRACTION=0.1` are both fractions of the complete
selected pool; the scripts convert the latter into a 12.5% holdout of the
outer Train pool.

All splits are class-stratified and deterministic under `SPLIT_SEED`. Keep
dataset selection, sample cap, and split seed fixed when comparing methods.
Sequence extraction defaults to DarkFlow's native Rust FlowTable via the
shared HyperTor raw SQLite cache. `PCAP_BACKEND=scapy` selects Scapy for
sequences. NetMamba bytes always use Scapy; NetMamba+ bytes are replayed
with Scapy using the sequence flow's packet ordinals. Both backends use the
same capture-local DarkFlow lifecycle. `ACTIVE_TIMEOUT=120` and
`IDLE_TIMEOUT=30` apply to both TCP and UDP using strict whole-second expiry.
TCP reset or acknowledged FINs close a flow. A new SYN does not split a live
flow; after any export, any next transport packet can create a new instance.
The 5-second expiration sweep interval does not itself define a new flow.
Rebuild any data or checkpoints produced under the old `cicflowmeter` policy.
Validation is used for checkpoint selection.
Test metrics are computed only after loading the best Validation checkpoint.

### LEXNet validation schedule

The model, objective, optimizer, batch sampling and prototype schedule are
unchanged. By default `LEXNET_VAL_EVERY=0`, `LEXNET_VAL_PASSES=10` means
validate every ten nominal passes over the training pool, plus immediately
after each prototype push. A nominal pass counts primary random batch draws,
not actual epochs or head-only updates. `LEXNET_VAL_PATIENCE=20` requires at
least twenty regular intervals without a better validation checkpoint, at
least two push intervals, and at least `LEXNET_VAL_MIN_PATIENCE_STEPS=3000`
primary optimizer steps, after warm-up/prototype growth has completed or the
last best checkpoint (whichever is later). The step floor protects small
training pools; it can be overridden independently.
Extra push evaluations do not shorten the patience horizon. Selection remains
highest validation accuracy, then weighted F1. Set `LEXNET_VAL_EVERY=250`
for a fixed-step cadence or `LEXNET_VAL_PATIENCE=0` to disable early stopping.
`LEXNET_TRAIN_STEPS=10000` remains the maximum. Native NetMamba and NetMamba+
epoch schedules and checkpoint selection are unchanged.

The preparation scripts retain the model-specific native inputs:

- LEXNet: signed-size/direction sequence from DarkFlow's `pkt_dir_seq` and
  `pkt_len_seq`; its MinMax scalers are fit on Train only.
- NetMamba: the official 5-packet, 1600-byte representation; each row is saved
  as a 40×40 grayscale PNG for the official `ImageFolder` loader.
- NetMamba+: the official 5×320-byte input plus 20-step signed-size and IAT
  sequences from DarkFlow's native direction, packet length and elapsed time
  features, written in the JSON format expected by its native loader. Byte
  encoding stays unchanged; packet ordinals keep bytes and sequences aligned.
  The HyperTor NPZ cache stores shifted sizes and encoded IATs; the preparation
  script reverses those transforms before serialization because the native
  JSON loader applies them itself.

No TCP augmentation is enabled in this baseline, so the comparison starts from
clean inputs for all three methods.

## Environment requirements

The codebases may need different Python environments:

- `LEXNET_PYTHON`: environment containing HyperTor, Scapy, PyTorch, sklearn,
  the LEXNet dependencies, and `darkflow_native` (CPython 3.11+).
- `NETMAMBA_PYTHON`: environment containing the NetMamba dependencies
  (including its Mamba implementation), HyperTor, and Scapy. It is used for
  both NetMamba data preparation and fine-tuning. No Rust binding is needed,
  including for a cold cache (Python 3.10 remains supported).
- `HYPERTOR_PYTHON`: environment containing HyperTor, Scapy, NumPy, tqdm, and
  `darkflow_native` (CPython 3.11+). It prepares NetMamba+ data without importing
  the NetMamba+ model.
- `NETMAMBAPLUS_PYTHON`: environment containing the NetMamba+ model dependencies
  (including its Mamba implementation), PyTorch, timm, sklearn, and TensorBoard.

The launcher defaults `LEXNET_PYTHON` to `HYPERTOR_PYTHON`; set the variables
explicitly if your environments differ. Install the binding in the extraction
environments using `PYTHON=/path/to/python ./scripts/install_darkflow_binding.sh`
from the repository root. The NetMamba+ training-only environment does not
need the binding when preparation uses a separate interpreter.

The `*_ADAPTER_ROOT` variables point to this HyperTor checkout's adapter files
and default to `data/exps/LEXNet`, `data/exps/NetMamba`, and
`data/exps/NetMambaPlus`. The corresponding `*_ROOT` variables point to the
original model source trees and default to those same directories. If you keep
the upstream model code elsewhere, set `LEXNET_ROOT`, `NETMAMBA_ROOT`, or
`NETMAMBAPLUS_ROOT` to those external roots while leaving the adapter roots at
the locations inside this HyperTor checkout.

## Run

From this directory:

```bash
DATA_ROOT=/workspace/hypertor/data \
LABEL_MAP=/workspace/hypertor/label_map.json \
HYPERTOR_ROOT=/workspace/hypertor \
LEXNET_ROOT=/workspace/hypertor/data/exps/LEXNet \
NETMAMBA_ROOT=/workspace/hypertor/data/exps/NetMamba \
NETMAMBAPLUS_ROOT=/workspace/hypertor/data/exps/NetMambaPlus \
HYPERTOR_PYTHON=/envs/hypertor/bin/python \
LEXNET_PYTHON=/envs/hypertor/bin/python \
NETMAMBA_PYTHON=/envs/netmamba/bin/python \
NETMAMBAPLUS_PYTHON=/envs/netmambaplus/bin/python \
NETMAMBA_CHECKPOINT=/path/to/pre-train.pth \
NETMAMBAPLUS_CHECKPOINT=/path/to/fuse3_mamba_pretrain.pth \
DATASETS=cicdarknet \
METHODS="lexnet netmamba netmambaplus" \
CUDA_VISIBLE_DEVICES=0 \
bash run_supervised_all.sh
```

To run all four datasets:

```bash
DATASETS="cicdarknet tcub safesurf2025 sc" bash run_supervised_all.sh
```

To run one method only:

```bash
METHODS="netmamba" DATASETS="sc" bash run_supervised_all.sh
```

To use a small run for checking the pipeline (not for reporting final
performance):

```bash
LEXNET_TRAIN_STEPS=500 \
NETMAMBA_EPOCHS=3 \
NETMAMBAPLUS_EPOCHS=3 \
DATASETS=sc \
bash run_supervised_all.sh
```

The default is `PCAP_BACKEND=darkflow`. To run all models with Scapy:

```bash
PCAP_BACKEND=scapy bash run_supervised_all.sh
```

Direct preparation entry points use `--pcap-backend=darkflow` or
`--pcap-backend=scapy`. Both backends have separate cache/result identities.
Install the DarkFlow binding into each model's Python environment when
using the native backend.

## Important environment variables

| Variable | Default | Meaning |
|---|---:|---|
| `METHODS` | `lexnet netmamba netmambaplus` | Methods to run |
| `DATASETS` | `sc` | Dataset IDs |
| `TRAIN_FRACTION` | `0.8` | Outer Train fraction |
| `VAL_FRACTION` | `0.1` | Validation fraction of the complete selected pool |
| `SPLIT_SEED` | `2026` | Deterministic data split seed |
| `SAMPLES_PER_LABEL` | `0` | `0` keeps all eligible flows |
| `MIN_FLOW_PACKETS` | `5` | Minimum packets per selected flow |
| `PCAP_BACKEND` | `darkflow` | DarkFlow native flows or Scapy flows for all models |
| `INCLUDE_UDP` | `1` | Include UDP flows |
| `PCAP_DEDUPLICATE` | `0` | Opt-in source PCAP deduplication |
| `LEXNET_TRAIN_STEPS` | `10000` | LEXNet source-training steps |
| `NETMAMBA_EPOCHS` | `120` | NetMamba fine-tuning epochs |
| `NETMAMBAPLUS_EPOCHS` | `120` | NetMamba+ fine-tuning epochs |
| `REBUILD_CACHE` | `0` | Rebuild the NetMamba/NetMamba+ prepared caches |

The default class policy is shared with the other baselines in this repository:
`cicdarknet` and `tcub` use global classes `0-7`; `safesurf2025` and `sc` use
`0-3,5-7`. `CLASS_LABELS` can override the class list for a single-dataset run.
`DATA_PCAP_DIR` can override the PCAP root for a single-dataset run.

## Outputs

Results are written under:

```text
results/supervised_baselines/<dataset>/<method>/<split-tag>/seed<seed>/
```

Each method reports metrics for the same best-Validation checkpoint:

- `train_eval_stats.json`
- `val_eval_stats.json`
- `test_stats.json` (LEXNet uses `test_eval_stats.json`)
- `checkpoint-best.pth`

LEXNet also writes `history.csv` and `results.json`. NetMamba+ writes
`confusion_matrix.pdf`. Prepared NetMamba image folders and NetMamba+ JSON
files are under `results/supervised_baselines/_data/`.

After native fine-tuning, the launcher evaluates the best checkpoint on
Train and Validation using each model's native data loader. It reuses the
upstream `test_stats.json` generated after checkpoint selection, so Test is not
evaluated a second time. The vendored NetMamba training loader uses
`drop_last=False`, so a smaller final batch is not silently discarded.
