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

## Normalization parity with Google Research HyperTransformer

The official target CNN calls `BatchNormalization(training=True)` even during
evaluation. The default here is `HyperTransformerBatchNorm2d`: it uses current
batch moments in both train and eval, with trainable scale/offset. Its
`epsilon=1e-3` and PyTorch `momentum=0.01` correspond to the upstream TensorFlow
defaults `epsilon=0.001` and `momentum=0.99`. The traffic CNN block order is
Conv -> ReLU -> MaxPool -> BatchNorm, matching the reference `act_after_bn=False`
path; its pool is adapted to the traffic tensor shape. MAML suppresses in-place running
stat updates inside `torch.func.grad` and mirrors them in no-grad forwards.

`--norm group` and `--norm running-batch` remain available as ablations, but
are not the reference default. The MAML traffic backbone remains three
convolutional blocks; this aligns BN semantics and block order, not the full
four-block reference architecture.
