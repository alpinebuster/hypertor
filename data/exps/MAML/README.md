# MAML

> `https://github.com/pytorch/pytorch/tree/main/functorch/examples/maml_omniglot`

## Getting Started

```sh
cd path/to/hypertor
poetry install --extras gpu
source $(poetry env info -p)/bin/activate
cd path/to/MAML
export PYTHONPATH="path/to/hypertor:path/to/MAML:$PYTHONPATH"
python maml_tor.py --smoke-test
```

## Reference parity and traffic adaptation

`maml_tor.py` keeps the PyTorch functorch MAML update rule: five differentiable
inner-loop SGD steps (default LR 0.1), second-order gradients, and an outer
Adam optimizer (default LR 1e-3). The outer meta-batch defaults to 32 tasks, as
in the upstream Omniglot example. Query/support objectives use ordinary
sample-mean cross entropy. `--train-steps` is an explicit flow-dataset update
budget; it is not claimed to be numerically equivalent to the Omniglot
loader's image-class epoch count.

The traffic input remains `[B, 1, 3, T]`, with these channels in order:
signed log packet length, signed log relative elapsed time, and signed log
IAT. Packet direction is multiplied into all three channels. Relative time is
rebased so the first packet is zero; IAT is differenced from the unsigned,
chronologically ordered timestamps before applying the current packet's
direction. Fixed physical reference scales and `log1p` are shared with
HyperTor/ProtoNet; no statistics are fitted on the Test split. The convolution
and pooling geometry preserves the three feature rows and pools only along
packet time; this is an input-domain adaptation, not a change to MAML's
inner/outer optimization rule.

## Normalization under train/test distribution shift

The traffic model defaults to `--norm group` (`GroupNorm(1, channels)`). It
does not keep train-set running means/variances and normalizes each flow
independently, so a query's representation does not depend on unrelated
queries in the same batch. `--norm batch` remains available as an explicit
transductive ablation: with `track_running_stats=False`, it uses the current
support or query batch statistics even in evaluation.
