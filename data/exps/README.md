# HyperTor comparison experiments

The baseline adapters in this directory share HyperTor's PCAP flow cache and
flow-level train/test split where supported. Use the corresponding
`run_*_all.sh` launcher for full comparison runs; each launcher now records its
own invocation and every child Python command automatically.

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

## HyperTor ablation runner

`scripts/run_experiments.py` uses the same convention and additionally writes
`train.log`, `evaluate.log`, `run.log`, `commands.sh`, and `run_metadata.json`
inside every unique run directory. Its timestamped batch log and expanded
train/evaluate command list are placed in `${RESULT_ROOT}/_logs/` (or the path
provided with `--log-root`).

Example dry run:

```bash
python scripts/run_experiments.py \
  --tables tcpaug --datasets sc --dry-run \
  --result-root ./results/paper_ablation
```

The dry run does not train models; it still records the planned commands and
launcher log so the experiment plan can be audited before execution.
