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

The traffic input remains `[B, 1, 3, T]`, with the three HyperTor features in
this order: `pkt_dir_seq`, `pkt_len_seq`, `pkt_usec_seq`. The convolution and
pooling geometry is adapted to preserve the three feature rows and pool only
along packet time; this is an input-domain adaptation, not a change to MAML's
inner/outer optimization rule.
