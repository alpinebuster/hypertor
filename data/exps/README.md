# HyperTor comparison experiments

The baseline adapters in this directory share HyperTor's PCAP flow cache and
flow-level train/test split where supported. Use the corresponding
`run_*_all.sh` launcher for full comparison runs; each launcher now records its
own invocation and every child Python command automatically.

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
requested K. The default 25% validation split is then taken only from outer
Train, yielding approximately 60% Fit/Train, 20% Validation, and 20% Test.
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
intentional per-class cap is desired.

## Global and model-local class IDs

The comparison launchers pass global class IDs from the shared label map. The
selected SafeSurf2025/Tor and SC/TOR datasets have no P2P class, so they use
`0-3,5-7`; CICDarknet and TCUB retain `0-7`. The existing model-side samplers
map each selected global class to contiguous episode-local labels with
`enumerate()` (`0..6` for SafeSurf2025/SC, `0..7` for CICDarknet/TCUB). Global
IDs remain in the raw/split caches and result metadata.

## Automatic logs and command records

For each run, the launcher creates the output directory and writes:

- `run.log` — combined stdout/stderr, start/end timestamps, exit status, and
  the exact shell-escaped command.
- `command.sh` — replayable command with the working directory and relevant
  environment variables (`CUDA_VISIBLE_DEVICES`, `PYTHONPATH`, dataset paths,
  seeds, and model-specific settings).
- Model-specific outputs such as `results.json`, checkpoints, and cache
  metadata remain alongside these files.

At the batch level, logs are stored under `${RESULT_ROOT}/_logs/` by default:

- `<launcher>_<timestamp>.log` — complete launcher output, including failures.
- `<launcher>_<timestamp>.command.sh` — the original launcher invocation and
  its arguments/environment.

Set `LOG_ROOT=/path/to/logs` to move batch-level logs elsewhere. Per-run
`run.log` and `command.sh` remain in each run's output directory. The
NetMamba+ preparation stage is separately recorded under
`${RESULT_ROOT}/_logs/prepare/<dataset>/`.
