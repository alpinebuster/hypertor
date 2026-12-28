# Supervised LEXNet baseline

`run_supervised_all.sh` runs the original LEXNet supervised training schedule
on HyperTor's raw PCAP pools. It uses the same native DarkFlow `FlowReader`
that is used by DarkFlow's RustiFlow-derived `FlowTable`; there is no Scapy or
Python flow-partition fallback.

```bash
DATA_ROOT=/path/to/data \
CACHE_ROOT=/path/to/data \
HYPERTOR_ROOT=/path/to/hypertor \
LEXNET_ROOT=/path/to/hypertor/data/exps/LEXNet \
LEXNET_ADAPTER_ROOT=/path/to/hypertor/data/exps/LEXNet \
LEXNET_PYTHON=/path/to/python \
DATASETS=cicdarknet SEEDS=2026 \
bash data/exps/supervised/run_supervised_all.sh
```

The defaults follow the LEXNet experiment contract: `SEQLEN=20`,
`MIN_FLOW_PACKETS=16`, `PACKET_LIMIT=SEQLEN`, `IDLE_TIMEOUT=120`, and
`ACTIVE_TIMEOUT=3600`. `MIN_FLOW_PACKETS` is the single canonical environment
variable; do not set a second `LEXNET_MIN_FLOW_PACKETS` alias.

The dataset is split by original flow into Fit/Validation/Test. With the
usual `TRAIN_FRACTION=0.8` and `VAL_FRACTION=0.1`, the intended split is
approximately 72:8:20. MinMax scalers are fit on Fit only and reused unchanged
for Validation and Test. Test is evaluated once after restoring the best
Validation checkpoint.

Batch diagnostics are enabled by default. Each logged batch reports input
shape/range/mean/std and a short input prefix, target and prediction class
histograms, logits and prototype-distance statistics, loss, and accuracy.
Set `BATCH_LOG_EVERY=0` to disable these records or a larger positive integer
to sample batches. The same diagnostic format is used by the few-shot adapter
in `../LEXNet/lexnet_tor.py`.

Malformed PCAPs are skipped as whole source files. The exact parser error and
byte offset are recorded in the cache's `pcap_errors/darkflow-darkflow-*.json`
report; remaining valid captures continue to load. Native binding/configuration
errors are not treated as corrupt captures and still fail fast.
