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
