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

## Omniglot reference validation (PyTorch)

Reference: [Google Research HyperTransformer](https://github.com/google-research/google-research/tree/master/hypertransformer) and its [original Omniglot 1-shot recipe](https://github.com/google-research/google-research/blob/master/hypertransformer/tf/scripts/omniglot_1shot_v1.sh) and [5-shot wrapper](https://github.com/google-research/google-research/blob/master/hypertransformer/tf/scripts/omniglot_5shot_v1.sh).

The PyTorch port also supports the original HyperTransformer Omniglot image task.
The loader accepts the upstream `omniglot.npy` cache (`[1623, 20, H, W]`) or
will download the official background/evaluation images through torchvision and
write that cache under `--data_numpy_dir`.

The numeric class split follows the upstream HyperTransformer script:

- Train: classes `0-1149`
- Validation: classes `1150-1199`
- Test: classes `1200-1622`

For an exact label ordering, provide the original upstream `omniglot.npy`
cache. If no cache is present, the fallback combines torchvision's background
then evaluation split in sorted character order. This deterministic fallback
is suitable for checking the PyTorch model/data path, but its class IDs are not
guaranteed to match the TFDS-generated upstream cache byte-for-byte.

The Python launcher defaults to the upstream **5-shot, 20-way** protocol (`samples_transformer=100`, `samples_cnn=100`) and the full 4,000,000-step training schedule. Use `--shot 1` to select the upstream 1-shot setting.

Run the full 5-shot experiment (default):

```bash
python scripts/run_omniglot.py
```

Run a short end-to-end smoke test (2 training steps + episodic evaluation):

```bash
python scripts/run_omniglot.py smoke
```

To run with a specific virtual environment, either activate it before invoking the launcher or set `HYPERTOR_PYTHON=/path/to/hypertor/bin/python`. The launcher also accepts `--shot 1` and `--shot 5` (default: 5).

The Python launcher checks `torch`, `torchvision`, and `tensorboard` before starting,
then writes `commands.sh`, `manifest.json`, `run_metadata.json`,
`data_metadata.json`, and `experiment.log` into a timestamped run directory.
It uses the vanilla HyperTransformer path (no DarkFlow, variable prototypes,
or support-conditioned BatchNorm) and the reference SGD/exponential-decay
optimizer. The project-wide AdamW default remains unchanged for traffic runs.
