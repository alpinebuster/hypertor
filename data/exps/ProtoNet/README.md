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

## Normalization parity with Google Research HyperTransformer

The official target CNN calls `BatchNormalization(training=True)` even during
evaluation. The default here is `HyperTransformerBatchNorm2d`: it uses current
batch moments in both train and eval, with trainable scale/offset. Its
`epsilon=1e-3` and PyTorch `momentum=0.01` correspond to the upstream TensorFlow
defaults `epsilon=0.001` and `momentum=0.99`. The traffic CNN block order is
Conv -> ReLU -> MaxPool -> BatchNorm, matching the reference `act_after_bn=False`
path; its pool is adapted to the traffic tensor shape.

`--norm group` and `--norm running-batch` remain available as ablations, but
are not the reference default. The ProtoNet traffic encoder remains a compact
three-block backbone; this aligns BN semantics and block order, not the full
four-block reference architecture.
