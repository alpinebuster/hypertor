# HyperTransformer

> `https://github.com/alpinebuster/hypertransformer-pytorch` & `https://github.com/google-research/google-research/tree/master/hypertransformer`


## Normalization reference

The Google Research HyperTransformer paper specifies a target CNN made of four
3x3 convolutional layers, each followed by Batch Normalization, nonlinearity,
and stride-2 max-pooling. BN affine variables are learned rather than generated.
The official TensorFlow Transformer implementation uses
`tf.keras.layers.LayerNormalization(epsilon=1e-6)` for its Transformer encoder
(and decoder) residual blocks. In this repository, the corresponding split is:

- `hypertor/core/layerwise.py`: target-CNN `HyperTransformerBatchNorm2d` uses
  current-batch moments in both train and eval, matching the upstream
  `self.bn(output, training=True)` call. Its default block order is
  Conv -> activation -> max-pool -> BN. It uses `eps=1e-3` and PyTorch
  `momentum=0.01` (equivalent to TensorFlow `momentum=0.99`).
- `hypertor/core/transformer.py`: LayerNorm with `eps=1e-6` on the hidden
  dimension.
- MAML and ProtoNet traffic CNN encoders: `HyperTransformerBatchNorm2d` by
  default, matching the reference forward behavior; GroupNorm and running-stat
  evaluation remain explicit ablations.

References:
- https://proceedings.mlr.press/v162/zhmoginov22a/zhmoginov22a.pdf (Section 5.1)
- https://github.com/google-research/google-research/blob/master/hypertransformer/tf/core/transformer.py
- https://github.com/google-research/google-research/blob/master/hypertransformer/tf/core/layerwise.py
