# LEXNet

> `https://github.com/XAIseries/LEXNet`

## Getting Started

```sh
cd path/to/hypertor
poetry install --extras gpu
source $(poetry env info -p)/bin/activate
cd path/to/LEXNet
export PYTHONPATH="path/to/hypertor:path/to/LEXNet:$PYTHONPATH"
python lexnet_tor.py --smoke-test --device cpu
```


## Few-shot source pretraining

`lexnet_tor.py` keeps the original LEXNet input representation: the first
`--seqlen` packets are represented as signed packet lengths
(`direction * packet_length`). `--seqlen` is configurable from 16 to 1024;
`--packet-limit` must be at least that value and defaults to it. Flow selection
requires at least 16 real packets by default (`--min-flow-packets 16`), so
shorter flows are not represented primarily by zero padding. The few-shot
adapter intentionally does not add IAT; HyperTor's separate input contains
direction, packet length, and per-packet IAT.

Example for a 1024-packet input:

```sh
python lexnet_tor.py --seqlen 1024 --packet-limit 1024 --min-flow-packets 16
```

The source model now follows the upstream LEXNet epoch schedule by default:

- 1000 source epochs, batch size 1024.
- 5 warm epochs (the upstream condition is `epoch < warm_epochs`).
- Separate Warm, Joint, and Last-Layer Adam optimizers.
- Joint-phase StepLR every 100 epochs with gamma 0.5.
- Prototype push every 20 epochs, starting at global epoch 10 (the first push
  is epoch 20; the upstream `range(epochs)` excludes epoch 1000).
- 20 complete Last-Layer-only epochs after each non-growth push.
- Prototype growth is unlimited by default and follows the upstream P75/P90
  policy before epoch 100.

The few-shot adapter retains Flow-disjoint source/validation/test splits,
support-only target adaptation, and episodic validation. Episodic validation is
run every 10 source epochs by default; early stopping is disabled unless
`--val-patience` is set to a positive number.
