# MetaRockETC

> `https://github.com/MetaRockETC/MeTaRockETC`

## Getting Started

```sh
cd path/to/hypertor
poetry install --extras gpu
source $(poetry env info -p)/bin/activate
cd path/to/MetaRockETC
export PYTHONPATH="path/to/hypertor:path/to/MetaRockETC:$PYTHONPATH"
python metarocketc_tor.py --reference-smoke-test
python metarocketc_tor.py --smoke-test --device cpu
```

## Native input feature view

The original preprocessing represents each flow with two time series: packet
size and packet time. The HyperTor adapter preserves that two-series contract:
`pkt_dir_seq * pkt_len_seq` forms signed packet sizes, and first differences
of `pkt_usec_seq` form inter-arrival times in seconds. It therefore uses a
`[N, 1, 2, T]` model input rather than inheriting HyperTor's three-plane input
or the shared cache's full 15-field raw schema.
