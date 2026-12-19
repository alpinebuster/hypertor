# NetMambaPlus

> `https://github.com/wangtz19/NetMambaPlus`

## Getting Started

- Install CUDA:

  ```sh
  wget https://developer.download.nvidia.com/compute/cuda/12.9.2/local_installers/cuda_12.9.2_575.57.08_linux.run
  sudo sh cuda_12.9.2_575.57.08_linux.run
  export CUDA_HOME=/usr/local/cuda-12.9
  export PATH=$CUDA_HOME/bin:$PATH
  export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
  ```

- Create virtual environment with `python-3.10.13+`

  ```sh
  conda create -n MAMBA python=3.10.13
  conda activate MAMBA

  # or
  curl -fsSL https://pyenv.run | bash
  pyenv install 3.11.15
  pyenv shell 3.11.15
  pyenv virtualenv netmambaplus
  pyenv activate netmambaplus
  pip install "setuptools<81"
  ```

- Install torch-2.2.0 + torchvision-0.17.0 with cu121

  ```sh
  pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
  pip install torch==2.2.0 torchvision==0.17.0 --index-url https://download.pytorch.org/whl/cu121
  ```

- Install mamba_ssm-1.1.1 + causal_conv1d-1.1.2.post1

  ```sh
  cd mamba-1p1p1
  export CUDA_HOME=/usr/local/cuda-12
  export PATH=$CUDA_HOME/bin:$PATH
  export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
  pip install ninja
  pip install numpy==1.26.4
  pip install --no-build-isolation -v .
  cd ..
  ```

- Install others

  ```sh
  pip install -r requirements.txt
  ```

- Install flash-attn-2.7.4.post1

  ```sh
  pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
  ```

- Fast Test

  ```sh
  DATASETS="sc" \
  SHOTS="10" \
  AUGS="no_aug aug" \
  RESULT_ROOT="./results/debug_netmambaplus" \
  CHECKPOINT=../checkpoints/fuse3_mamba_pretrain.pth \
  bash run_netmambaplus_all.sh \
      --ft-steps 2 \
      --ft-batch-size 4 \
      --query-batch-size 16 \
      --eval-episodes 5 \
      --warmup 2 \
      --log-every 1
  ```
