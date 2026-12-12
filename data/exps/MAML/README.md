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
