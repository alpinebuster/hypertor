# MeTaRockETC

Upstream implementation: <https://github.com/MetaRockETC/MeTaRockETC>

## Getting started

Run from the HyperTor Poetry environment (the repository root currently requires
Python 3.12+):

```sh
cd path/to/hypertor
poetry install --extras gpu --with metarocketc
source "$(poetry env info -p)/bin/activate"
export PYTHONPATH="$PWD:$PWD/data/exps/MetaRockETC:${PYTHONPATH:-}"
cd data/exps/MetaRockETC
CUDA_VISIBLE_DEVICES= python metarocketc_tor.py --reference-smoke-test --device cpu
CUDA_VISIBLE_DEVICES= python metarocketc_tor.py --smoke-test --device cpu
python -m unittest discover -s tests -v
```

## Native MeTaRockETC input (not HyperTor model features)

The upstream preprocessing writes two time-series channels per flow: packet
size and packet time. The original training entry point uses an input shape of
`(2, 2, 40)`. Its `preprocess.py` reads the `packet_` and `time_` columns as
provided (and explicitly signs GoogleHome packet sizes with direction); it
does not document how every dataset's `time_` column was generated. This
adapter constructs the two-channel contract directly from raw PCAP records:

1. `signed_packet_size = packet_direction * IP_packet_length_bytes`.
2. `packet_IAT_seconds = diff(relative_packet_timestamp_us) / 1_000_000`, with
   the first packet's IAT set to zero.

Packets are stably ordered by timestamp, then truncated or zero-padded to 40
packets by default. The model receives `[N, 1, 2, 40]`; the singleton dimension
is removed before the original MLP/MultiRocket backbone is called.

The timestamp-to-IAT conversion is explicit: raw cumulative microsecond
timestamps are differenced once. If importing an already-preprocessed dataset
whose `time_` column is already an IAT, do not apply this conversion again.

The shared HyperTor SQLite cache is used only for raw packet records, protocol
metadata, and original Flow identity. The MeTaRockETC path does **not** call
HyperTor's normalized 15-feature view, feature-axis selector, or normalization
inverse. Only the raw direction, packet length, and timestamp fields are used
to construct the two native input channels.

## Model and traffic-training profile

The traffic-specific upstream `experiment_config/MeTAL_ALFA.json` is the
reference profile. The integration keeps the original components:

- MultiRocket (`num_features=50000`) over the two-channel packet time series.
- `MLPReLUNormNetwork` with 128 hidden units and 4 stages.
- MAML inner adaptation with 5 steps and initial inner LR `0.01`.
- Learned support/query loss networks and adapters.
- ALFA update rule enabled by default; pass `--no-alfa` for the non-ALFA
  MeTAL variant.
- 5-way episodes, 5-shot Support, 15-query samples, and meta-batches of 2.
- Meta LR and minimum LR both `0.001`; second-order updates from the first step;
  multi-step outer-loss optimization is disabled by default.
- 10,000 outer updates (100 epochs x 100 iterations); the cosine scheduler
  advances once per epoch, as in the upstream trainer.
- 60/20/20 Fit/Validation/Test split (the outer Train pool is 80%, with 25% of
  that pool reserved for clean validation); fixed K/Q is the default.
- 50 evaluation episodes by default, matching the traffic config; increase
  `--eval-episodes` for a lower-variance extended evaluation.

The episode sampler additionally keeps original Flow IDs disjoint between
Support and Query. Augmented views of a Flow are grouped under the same ID, so
an episode can use at most one view of each source Flow. Test data is always
clean and unaugmented. TCP simulation is an optional HyperTor data-augmentation
extension, not a MeTaRockETC input feature; the batch script defaults to
`AUGS=no_aug`.

## Run the dataset grid

```sh
DATA_ROOT=/data CACHE_ROOT=/data/cache \
HYPERTOR_ROOT=/workspace/hypertor \
CUDA_VISIBLE_DEVICES=0 \
bash run_metarocketc_all.sh
```

To include the optional TCP-simulation comparison, set `AUGS="no_aug aug"`.
