# NetMamba

> `https://github.com/wangtz19/NetMamba`

## Getting Started

- Install CUDA:

    ```sh
    wget https://developer.download.nvidia.com/compute/cuda/12.9.2/local_installers/cuda_12.9.2_575.57.08_linux.run
    sudo sh cuda_12.9.2_575.57.08_linux.run
    export CUDA_HOME=/usr/local/cuda-12.9
    export PATH=$CUDA_HOME/bin:$PATH
    export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
    ```

- Create python environment
  - `curl -fsSL https://pyenv.run | bash`
  - `pyenv install 3.10.13`
  - `pyenv shell 3.10.13`
  - `pyenv virtualenv 3.10.13 netmamba`
  - `pyenv activate netmamba`
- Install PyTorch 2.1.1+cu121 (we conduct experiments on this version)
  - `pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple`
  - `pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121`
- Install Mamba 1.1.1
  - `cd mamba-1p1p1`
  - `export CUDA_HOME=/usr/local/cuda-12`
  - `export PATH=$CUDA_HOME/bin:$PATH`
  - `export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH`
  - `pip install packaging wheel`
  - `pip install --no-build-isolation -e .`
- Install other dependent libraries
  - `cd ..`
  - `pip install -r requirements.txt --no-build-isolation`
- Fast Test
  - `python netmamba_byte_tor.py --smoke-test`
  - `CUDA_VISIBLE_DEVICES=0 python netmamba_byte_tor.py --cuda-smoke-test --checkpoint ./pre-train.pth`


### HyperTor PCAP extraction

NetMamba remains byte-only at the model input, but flow membership and packet
ordinals come exclusively from the native DarkFlow FlowReader. `FrameReader`
retrieves those exact original frames, and Scapy is used only to decode the
selected raw bytes for the upstream byte encoder. Scapy never partitions the
capture or creates sequence features. The adapter process therefore requires
the CPython 3.11+ DarkFlow binding as well as the upstream NetMamba dependencies.
`IDLE_TIMEOUT` and `ACTIVE_TIMEOUT` control the shared Rust flow lifecycle
(defaults 30 and 120 seconds).
The byte-only model keeps its released fixed five-packet / 1600-byte input. It
has no variable 16..1024 packet `SEQLEN` because changing that would change the
pretrained model's input representation; `PACKET_LIMIT` controls only how much
raw flow prefix is cached, not how many packets the byte model consumes.
