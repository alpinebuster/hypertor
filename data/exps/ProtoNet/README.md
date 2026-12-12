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
