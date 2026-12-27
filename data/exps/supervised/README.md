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
same capture-local DarkFlow lifecycle. The default protocol policy is TCP-only;
`INCLUDE_UDP=1` opts into UDP and ICMPv4/v6. `ACTIVE_TIMEOUT=120` and
`IDLE_TIMEOUT=30` use the same strict whole-second expiry in both backends.
TCP reset or acknowledged FINs close a flow. A new SYN does not split a live
flow; after any export, the next packet in the selected protocol set can create
a new instance. The 5-second expiration sweep interval does not itself define
a new flow. Both backends preserve the capture clock without timestamp-era
normalization or outlier dropping.
Rebuild any data or checkpoints produced under the old `cicflowmeter` policy.
Validation is used for checkpoint selection.
Test metrics are computed only after loading the best Validation checkpoint.

### LEXNet supervised training schedule

The supervised entry point now follows the official LEXNet epoch-based
training policy while retaining HyperTor's flow-disjoint Train/Validation/Test
partitions. Defaults mirror `data/exps/LEXNet/configuration/config_1.yml`:
`LEXNET_EPOCHS=1000`, `LEXNET_BATCH_SIZE=1024`,
`LEXNET_WARM_EPOCHS=5`, `LEXNET_PUSH_FREQ=20`,
`LEXNET_PUSH_START=10`, and `LEXNET_PUSH_LAST_EPOCHS=20`. The upstream
condition is `epoch < warm_epochs`, so the default value 5 makes epochs 1-4
the Warm phase and starts Joint at epoch 5.
Warm, Joint, and Push/last-layer phases use three independent Adam optimizers.
The Joint optimizer uses `StepLR(step_size=100, gamma=0.5)`. Every main epoch
passes once through the shuffled Train loader. Prototype growth follows the
upstream policy: each class's minimum prototype distance is averaged over all
Train samples (not only that class's samples); growth is disabled from epoch
100, uses the 75th percentile before epoch 60, and the 90th percentile from
epoch 60 through 99. By default there is no per-class prototype cap
(`LEXNET_MAX_PROTOTYPES=0`). The signed packet-size input is not clipped at
1500 bytes; magnitude and direction are scaled separately as in the official
loader.

LEXNet accepts `--seqlen` from 16 through 1024 packets. `--packet-limit` must
be at least `--seqlen` (and no more than 1024); it defaults to the sequence
length in direct runs. LEXNet's `--min-flow-packets` defaults to 16 and must be between
16 and `--seqlen`, so the model does not train on flows with only two-to-five
real packets followed by mostly zero padding. For batch runs use
`LEXNET_SEQLEN`, `LEXNET_PACKET_LIMIT`, and `LEXNET_MIN_FLOW_PACKETS`.

Validation runs every epoch by default (`LEXNET_VAL_EVERY=1`) and selects the
best checkpoint by Validation accuracy, then weighted F1. Early stopping is
disabled by default (`LEXNET_VAL_PATIENCE=0`) so the full upstream epoch
schedule runs; a positive patience enables an optional supervised-protocol
extension. Test metrics are computed only after restoring the best
Validation checkpoint. The outer flow-disjoint split and Train-only scaler
fitting are intentional HyperTor adaptations, not changes to the LEXNet model.
Native NetMamba and NetMamba+ epoch schedules and checkpoint selection are
unchanged.

The preparation scripts retain the model-specific native inputs:

- LEXNet: signed-size/direction sequence from DarkFlow's `pkt_dir_seq` and
  `pkt_len_seq`; its MinMax scalers are fit on Train only.
- NetMamba: the official 5-packet, 1600-byte representation; each row is saved
  as a 40×40 grayscale PNG for the official `ImageFolder` loader.
- NetMamba+: the official fixed 10×160-byte input plus configurable signed-size
  and IAT sequences (default 20, range 16..1024) from DarkFlow's native
  direction, packet length and elapsed-time features, written in the JSON
  format expected by its native loader. Byte encoding stays unchanged; packet
  ordinals keep bytes and sequences aligned.
  The HyperTor NPZ cache stores shifted sizes and encoded IATs; the preparation
  script reverses those transforms before serialization because the native
  JSON loader applies them itself.

For sequence-aware methods, set `SEQLEN` to share one length across LEXNet and
NetMamba+; method-specific overrides are `LEXNET_SEQLEN` and
`NETMAMBAPLUS_SEQLEN`. The accepted range is 16..1024. `PACKET_LIMIT` is the
raw per-flow prefix retained by the cache and is automatically raised to at
least the selected sequence length (up to 1024). The NetMamba byte-only
baseline is intentionally fixed to its released five-packet/1600-byte input;
its raw `PACKET_LIMIT` does not change the model's input length.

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
LEXNET_EPOCHS=500 \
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
| `MIN_FLOW_PACKETS` | `5` | Minimum packets per selected flow for non-LEXNet baselines |
| `PCAP_BACKEND` | `darkflow` | DarkFlow native flows or Scapy flows for all models |
| `INCLUDE_UDP` | `0` | Opt in to UDP and ICMPv4/v6; default is TCP-only |
| `PCAP_DEDUPLICATE` | `0` | Opt-in source PCAP deduplication |
| `LEXNET_SEQLEN` | `20` | LEXNet input length, 16..1024 packets |
| `LEXNET_PACKET_LIMIT` | `PACKET_LIMIT` (at least `LEXNET_SEQLEN`) | Maximum raw packet prefix retained per LEXNet flow |
| `LEXNET_MIN_FLOW_PACKETS` | `16` | Minimum real packets per LEXNet flow, at most `LEXNET_SEQLEN` |
| `LEXNET_EPOCHS` | `1000` | LEXNet main training epochs |
| `LEXNET_BATCH_SIZE` | `1024` | LEXNet batch size |
| `LEXNET_WARM_EPOCHS` | `5` | LEXNet warm-up epochs |
| `LEXNET_PUSH_FREQ` | `20` | LEXNet prototype push interval |
| `LEXNET_PUSH_START` | `10` | Earliest LEXNet prototype push epoch |
| `LEXNET_PUSH_LAST_EPOCHS` | `20` | Last-layer-only epochs after a push |
| `LEXNET_VAL_EVERY` | `1` | Validation interval in main epochs |
| `LEXNET_VAL_PATIENCE` | `0` | Optional validation early-stopping patience |
| `LEXNET_MAX_PROTOTYPES` | `0` | Per-class prototype cap; 0 means unlimited |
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
