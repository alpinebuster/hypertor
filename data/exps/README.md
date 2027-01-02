# HyperTor comparison experiments

The baseline adapters in this directory share HyperTor's PCAP flow cache and
flow-level train/test split where supported. Use the corresponding
`run_*_all.sh` launcher for full comparison runs; each launcher now records its
own invocation and every child Python command automatically.

All six adapters and supervised preparation share the `darkflow` flow
contract (native DarkFlow FlowTable lifecycle). Within this shared flow-cache
pipeline, Scapy is reserved for the NetMamba/NetMamba+ byte modality. See
[the PCAP cache contract](../../docs/darkflow-pcap-cache.md). Re-extract old
`cicflowmeter` data and retrain; launcher output tags now use `flowdarkflow`.
The shared HyperTor/MAML/ProtoNet/MeTaRockETC adapters default to
`IDLE_TIMEOUT=30`, `ACTIVE_TIMEOUT=120` seconds. LEXNet uses the native
DarkFlow/RustiFlow CLI defaults `IDLE_TIMEOUT=120`, `ACTIVE_TIMEOUT=3600`.
The native FlowReader expiration sweep is 60 seconds (matching DarkFlow's
offline CLI); cache identities include the timeouts and sweep interval, so
the older five-second-sweep raw caches are not reused.

MAML, ProtoNet, MetaRockETC and few-shot LEXNet now wait 20 validation
checks without improvement (default interval: 250 optimizer steps), rather
than 8. `--val-patience` overrides the default in direct adapters, launchers
and the central experiment runner. The supervised LEXNet schedule is
described in [its README](supervised/README.md). HyperTor and the NetMamba
variants retain their fixed training/adaptation budgets and validation-based
checkpoint selection; they do not use patience-based early stopping.

## Capacity-aware few-shot episodes

All six `run_*_all.sh` comparison launchers now use
`SAMPLES_PER_LABEL=0` and enable `ADAPTIVE_QUERY=1` by default. A zero sample
cap means **all Eligible original flows**, not a 100-flow subset. The shared
planner computes an independent K/Q pair for every global class from that
class's disjoint Fit/Validation/Test pools:

1. Keep the requested K-shot whenever each pool has enough independent flows.
2. Reduce Q-query as needed, but keep at least one Query per class.
3. If even one Query cannot fit at the requested K, reduce that class's K until
   one Support and one Query fit.
4. Other classes keep their own feasible K/Q; no global minimum is imposed.
5. If a class has fewer than two eligible original flows in a required pool,
   stop with a clear error; sampling with replacement and cross-split overlap
   remain disabled.

Adaptive mode preserves the requested outer Train/Test ratio (default 80/20)
instead of moving extra Eligible flows from Train to Test to satisfy the
requested K. The default 10% validation split is then taken only from outer
Train, yielding 72% Fit/Train, 8% Validation, and 20% Test, matching the paper's
72:8:20 partition.
For small classes, the effective per-class K/Q may therefore be lower than the
requested 5/10/20-shot setting; the requested K/Q, each class's effective K/Q,
limiting pool, and per-class pool counts are written to the episode plan in the
run log and result metadata.
`k_shot`/`q_query` remain the requested scalar settings; use
`k_shot_by_class`/`q_query_by_class` for the actual episode sizes.

Set `ADAPTIVE_QUERY=0` when invoking a `run_*_all.sh` script, or pass
`--no-adaptive-query` to a direct Python adapter, to request fixed K/Q behavior
(some small classes may then fail capacity checks). Adaptive K/Q is the default
for both launchers and direct adapter invocations. In all launchers,
`SAMPLES_PER_LABEL=0` is the default; set a positive value only when an
intentional per-class cap is desired. Recursive PCAP inventory is also enabled
by default in all six launchers and direct adapters, so captures stored in
nested directories are not silently omitted (`--no-recursive` remains
available as an explicit opt-out).

The zero cap applies to the *candidate pool*, not to one episode: the
flow-disjoint Fit/Validation/Test partition assigns all Eligible original
flows to one of those pools, while each episode draws its class-wise K/Q
samples from the relevant pool. It does not put validation or Test flows into
gradient updates.

## Packet sequence length

Sequence-aware experiments accept packet sequence lengths from 16 through
1024. The HyperTor trainer and cache builder accept `--seqlen`; its legacy
`--flows_shape=3,T` and `--tcpsim_target_seq_len=T` remain supported and are
resolved to the same width. `scripts/run_experiments.py` accepts `--seq-len`
(or `--seqlen`) and defaults to 32. An explicitly supplied shared length is
inherited by LEXNet unless `--lexnet-seqlen` overrides it; without a shared
length, LEXNet keeps its original default of 20. The MAML, ProtoNet,
MetaRockETC, and NetMamba+ launchers accept `SEQLEN`; LEXNet accepts `SEQLEN`
(or `LEXNET_SEQLEN` in the supervised batch launcher).
`PACKET_LIMIT` controls the raw per-flow prefix retained by the PCAP cache and
must be at least the selected sequence length; launchers automatically raise
the default when it is too small (most use `max(256, SEQLEN)`, while the
standalone LEXNet launcher defaults to `SEQLEN`).

The NetMamba byte-only baseline is an intentional exception: its released
model consumes a fixed five-packet / 1600-byte representation, so a generic
16..1024 packet sequence length would not change its actual model input.
NetMamba+ keeps its fixed byte branch but supports a variable size/IAT sequence
length, with pretrained positional embeddings resized for the selected length.

## TCP sequence augmentation budget

For TCP sequence augmentation, `simulation_samples_perclass=0` means every
eligible TCP source Flow in the outer Train pool is augmented. The independent
`simulation_views_per_flow` setting controls the number of deterministic views
per selected source Flow. The experiment launcher sets it to
`--comparison-aug-variants` (2 by default), so HyperTor, MAML, ProtoNet and
MetaRockETC use two variants per TCP source Flow. The original clean view is
retained; HyperTor samples clean/augmented views 1:1, while episodic baselines
sample one row per source Flow (clean with probability 0.5, otherwise one of
the augmented variants uniformly). Thus, additional variants increase view
diversity without increasing a source Flow's episode-sampling weight. UDP,
Validation and Test flows remain unaugmented. Set a positive
`simulation_samples_perclass` only when an intentional per-class source-Flow
cap is required. The
`SimAll` setting combines Nagle coalescence/segmentation, packet shift, and
packet loss; the three individual settings isolate the corresponding Nagle,
shift, or loss operation. Nagle's packet coalescence/segmentation changes the
observed packet count and packet lengths; the separate retransmission-style
duplication operator remains disabled in this experiment matrix.

## HyperTransformer-compatible model defaults

The generated CNN keeps the upstream HyperTransformer BatchNorm behavior:
`BatchNormalization(training=True)` uses the current CNN input batch moments
for both Support and Query passes, including evaluation. There is no separate
Support-conditioned BatchNorm path.

The traffic experiment launcher defaults to `--optimizer=sgd` with zero
momentum and the original exponential-decay scheduler (default decay rate
`1.0`). `--optimizer=adamw` remains available as an explicit alternative. The
Omniglot reference run separately uses the upstream `0.02` learning rate,
`100000` decay steps, and `0.95` decay rate. The default shared flow feature extractor is
`3-layer` without extra BatchNorm; `2-layer-bn` and `3-layer-bn` remain
available for explicit ablations.

Traffic data must be supplied as raw PCAP through `--data_pcap_dir` and is
extracted/cached through DarkFlow. Legacy pre-extracted `.npy` traffic caches
are no longer accepted. Omniglot retains its separate image/NumPy loader.

## Global and model-local class IDs

The comparison launchers pass global class IDs from the shared label map. The
selected SafeSurf2025/Tor and SC/TOR datasets have no P2P class, so they use
`0-3,5-7`; CICDarknet and TCUB retain `0-7`. The existing model-side samplers
map each selected global class to contiguous episode-local labels with
`enumerate()` (`0..6` for SafeSurf2025/SC, `0..7` for CICDarknet/TCUB). Global
IDs remain in the raw/split caches and result metadata.

## Automatic logs, commands, and metadata

Every runnable experiment output directory keeps the same audit/replay files:

- `commands.sh` — executable replay script. It records the actual model command;
  multi-stage runs such as NetMamba+ and native supervised runs retain their
  preparation and training commands in execution order.
- `run_metadata.json` — method/dataset, normalized arguments, command, Python
  and host details, selected environment variables, timestamps, and final
  result checksum/status.
- `data_metadata.json` — model input schema, raw PCAP/cache paths, backend and
  flow policy, split protocol, class/flow counts, and cache/checkpoint hashes
  where applicable.
- `manifest.json` — stable run configuration and model input/data identity.
- `experiment.log` — timestamped Python stdout/stderr and logging output.

HyperTor also keeps its phase-specific `train.log`, `evaluate.log`, and
combined `run.log`. Existing model outputs such as `results.json`, checkpoints,
`episodes.csv`, and efficiency rows remain unchanged.

Direct comparison launchers write an executable
`<launcher>_<timestamp>_<pid>.commands.sh` under `${BATCH_COMMAND_DIR:-./results/_logs}`.
When orchestrated through `scripts/run_experiments.py`, the top-level runner
also retains its human-readable `run_experiments_*.commands.txt` invocation
record and per-dataset shell wrappers. A duplicate shell log is disabled by
default; set `KEEP_BATCH_LOG=1` only when an orchestration-level log is
explicitly required. NetMamba+ preparation commands are also retained in each
final run's `commands.sh`; reusable cache work products remain under
`${RESULT_ROOT}/_work/prepare/`.

## Method-specific input feature policy

The shared PCAP raw-flow cache retains its full 15-field extraction schema. This
is an extraction/cache schema, **not** a requirement that every model consume
all 15 fields. Each adapter builds its own model input; HyperTor's three-feature
restriction must not be applied globally to the baselines.

| Method | Model input used by this repository | Raw-field source / construction |
|---|---|---|
| HyperTor | Signed log packet length, signed log relative elapsed time, signed log IAT | Direction is multiplied into all three channels after chronological ordering; elapsed time is rebased to zero and IAT is derived before direction is applied. |
| MAML | Same three signed log channels as HyperTor | Shares HyperTor's exact preprocessing and fixed physical reference scales. |
| ProtoNet | Same three signed log channels as HyperTor | Shares HyperTor's exact preprocessing and fixed physical reference scales. |
| MeTaRockETC | Signed packet-size sequence + packet inter-arrival-time sequence (seconds) | `pkt_dir_seq * pkt_len_seq`; first differences of `pkt_usec_seq`. This matches the upstream two-series packet/time input rather than feeding the three raw planes. |
| LEXNet | Absolute packet-size + direction channels | Original LEXNet representation derived from `pkt_dir_seq` and `pkt_len_seq`, with its original train-fitted scalers. |
| NetMamba | Native packet-byte representation | Upstream NetMamba packet-prefix byte encoder; no normalized 15-field tensor is fed to the model. |
| NetMamba+ | Native packet bytes + size sequence + IAT sequence | Upstream byte representation plus its default `signed_sizes` sequence and inter-arrival-time sequence. The sequence sources are `pkt_dir_seq`, `pkt_len_seq`, and `pkt_usec_seq`. |

The 15-field `FEATURE_NAMES` tuple therefore remains available to the raw cache
and method-specific preprocessing. HyperTor's model-facing feature list is
separately declared as `HYPERTOR_FEATURE_NAMES`; its `--flows_shape` height is
fixed at 3. HyperTor, MAML and ProtoNet share the signed length/elapsed-time/IAT
view, while MeTaRockETC uses its original two-series representation. These
choices are written into each adapter's cache signature/result metadata so
stale arrays cannot be silently reused after a feature-view change.

## Unified few-shot experiment runner

Use `scripts/run_experiments.py` from the repository root for the paper's
few-shot experiments. It now accepts the same method/dataset/output selection
style as `scripts/run_supervised.py` (the latter remains the separate native
full-supervision validation entry point).

Run one baseline, with all five default seeds and both supported augmentation
settings for the selected shot:

```bash
python scripts/run_experiments.py \
    --method lexnet --dataset cicdarknet --shot 5 \
    --gpu 0 --output-dir results/fewshot/lexnet_cicdarknet
```

Use `--seed 2026` for one seed, `--aug no_aug` for only the clean setting,
`--model-python /path/to/python` to override one baseline's interpreter,
`--data-pcap-dir` to override a single dataset's raw PCAP root, and `--python`
for HyperTor/Poetry (including NetMamba+ data preparation). NetMamba and
NetMamba+ still default to the named `netmamba` and `netmambaplus` pyenv
virtualenvs. `--method` accepts `ours`/`hypertor`, `maml`, `protonet`,
`metarocketc`, `lexnet`, `netmamba`, `netmambaplus` (or `netmamba+`), and
`all`. Names are case-insensitive. A single baseline defaults to the main
comparison table; `all` (the default) actually runs both HyperTor and the
selected baselines. Use `--method ours` for the previous HyperTor-only
execution behavior.

Run one component-ablation cell (Aug=1, VP=0, FGUC=1, 10-shot):

```bash
python scripts/run_experiments.py \
    --method ours --dataset sc --table component --case 101:10 \
    --gpu 0 --output-dir results/fewshot/component_sc
```

`--table`/`--tables`, `--dataset`/`--datasets`, `--shot`/`--comparison-shots`,
`--aug`/`--main-augs` and `--seed`/`--seeds` accept lists. `--case` selects
an existing HyperTor table row or exact `row:column` (see generated scripts
and the experiment matrix). `--k` is the support budget for TCP augmentation,
VP, cost and auxiliary tables; component ablation retains its fixed 5/10/20
shot grid. `--shot` and `--aug` select the main-table comparison columns.

### Dry-run and collection

```bash
python scripts/run_experiments.py \
    --method all --datasets cicdarknet tcub safesurf2025 sc \
    --tables main tcpaug vp component auxiliary cost efficiency \
    --gpus 0 1 --dry-run --output-dir results/fewshot/paper
```

No PCAP extraction, model loading or training is performed by dry-run. The
printed command manifest under `_logs/` indexes:

- `<timestamp>_<dataset>.commands.txt`: runnable dataset entry point.
- `<timestamp>_commands/<dataset>/ours/<table>.sh`: one command per table
  configuration, with all selected seeds grouped.
- `<timestamp>_commands/<dataset>/baselines/<method>.sh`: one command per
  shot, with compatible augmentation settings and all seeds grouped.
- `run_all.sh` and `gpu_<id>.sh`: sequential all-experiment and per-GPU
  queues. Run either the all-experiment script, selected dataset/group
  scripts, or one queue per GPU; do not run overlapping selections.
- `collect.sh`: collect the exact shared result directory after the runs finish.
- `*.experiment_matrix.csv` and `*.experiment_matrix.json`: per-seed records,
  result paths, corresponding group scripts, GPU assignment and unavailable
  methods. HyperTransformer remains blocked because its adapter is absent;
  NetMamba's byte-only input does not have an augmented setting.

Each generated invocation is also independently copyable. All commands share
one result namespace; per-case reports are isolated in `partial/` and the
final collector writes the aggregate `results.csv` and selected TeX tables.
Both `--output-dir` and `--result-root` are base directories for new
invocations. Each run uses `runs/<YYYYMMDD_HHMMSS_microseconds_PID>`.
Generated dry-run case scripts explicitly pass `--output-dir-exact` to share
the planned batch namespace. Only use this option for the same batch; an
existing baseline case is rejected, while completed HyperTor cases are reused.
To collect a particular batch, pass `--collect-only --output-dir <actual-run-dir>`
or `--collect-only --result-root <base> --run-id <id>`. Subsequent collections
are saved under `reports/<id>` rather than overwriting earlier CSV/TeX tables.

`run_supervised.py` and the six traffic adapters likewise allocate independent
`runs/<id>` directories by default. Shell launchers reserve each case before
writing its command file. An explicit `--output-dir-exact` is accepted only for
a fresh case (or the command-only directory prepared by its launcher).
The cache directory is never timestamped: DarkFlow extraction caches remain
shared. For direct `hypertor.train`, `--train_log_dir` is a base directory;
use `--resume=true --train_log_dir=<actual-run-dir>` with the original training
configuration to resume an interrupted run. Completed runs are not resumed.
For direct `hypertor.evaluate`, provide the actual training directory; each
independent evaluation writes into `evaluations/<id>`. Managed train/eval
commands use `--run_dir_exact=true` and retain the canonical `eval/results.json`.
Do not replay an exact case into an old run; start a new batch instead.
Run the generated scripts in the same configured environment as dry-run,
particularly when setting external checkpoint paths or launcher-specific
hyperparameters through environment variables. The scripts do not implicitly
start nohup jobs or create duplicate shell logs.
