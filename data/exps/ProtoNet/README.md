# ProtoNet

> `https://github.com/sicara/easy-few-shot-learning.git`

```sh
cd path/to/hypertor
poetry install --extras gpu
source $(poetry env info -p)/bin/activate
cd path/to/ProtoNet
export PYTHONPATH="path/to/hypertor:path/to/ProtoNet:$PYTHONPATH"
python protonet_tor.py --smoke-test
```

## HyperTor traffic adaptation and EasyFSL reference

`protonet_tor.py` uses EasyFSL's `PrototypicalNetworks` implementation: class
prototypes are support-feature means, and query scores are negative,
unsquared Euclidean distances. Query training uses ordinary sample-mean
cross entropy. Evaluation reports EasyFSL-style sample-weighted query
accuracy; class-balanced accuracy is included as a secondary diagnostic.

The traffic tensor remains `[B, 1, 3, T]` with signed log packet length,
signed log relative elapsed time, and signed log IAT in that order. Packet
direction is multiplied into all three channels. Relative time starts at zero;
IAT is derived from the unsigned chronological timestamps before the current
packet's direction is applied. Fixed physical reference scales and `log1p`
are shared with HyperTor/MAML, with no statistics fitted on the Test split.
The compact three-block convolutional encoder is a traffic-specific backbone
because the EasyFSL example's image ResNet12 assumes RGB image geometry. The EasyFSL
episodic-training notebook's optimizer recipe is used by default: SGD,
momentum 0.9, weight decay 5e-4, 200 epochs, 500 episodes per epoch, and
MultiStepLR milestones 120/160 with gamma 0.1. One episode is used per
optimizer update by default.

## Normalization under train/test distribution shift

The default encoder uses `--norm group` (`GroupNorm(1, channels)`) rather
than BatchNorm running statistics. GroupNorm has no train-set running mean or
variance and normalizes each flow independently, so query predictions do not
depend on other queries in the evaluation batch. `--norm batch` remains an
explicit transductive ablation using current support/query batch statistics;
`--norm running-batch` is retained only for reproducing the previous
train-running-statistics behavior and may be sensitive to domain shift.
