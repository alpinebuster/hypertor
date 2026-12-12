# LEXNet

> `https://github.com/XAIseries/LEXNet`

## Getting Started

```sh
cd path/to/hypertor
poetry install --extras gpu
source $(poetry env info -p)/bin/activate
cd path/to/LEXNet
export PYTHONPATH="path/to/hypertor:path/to/LEXNet:$PYTHONPATH"
python lexnet_tor.py --smoke-test --device cpu
```
