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

The traffic tensor remains `[B, 1, 3, T]` with
`pkt_dir_seq`, `pkt_len_seq`, and `pkt_usec_seq` in that order. The compact
three-block convolutional encoder is a traffic-specific backbone because the
EasyFSL example's image ResNet12 assumes RGB image geometry. The EasyFSL
episodic-training notebook's optimizer recipe is used by default: SGD,
momentum 0.9, weight decay 5e-4, 200 epochs, 500 episodes per epoch, and
MultiStepLR milestones 120/160 with gamma 0.1. One episode is used per
optimizer update by default.
