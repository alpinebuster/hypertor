# NetMambaPlus

> `https://github.com/wangtz19/NetMambaPlus`

## Getting Started

### Install CUDA Toolkit

Install CUDA Toolkit 12.1.1:

``` sh
# Download CUDA 12.1.1
wget https://developer.download.nvidia.com/compute/cuda/12.1.1/local_installers/cuda_12.1.1_530.30.02_linux.run
# Install CUDA Toolkit
sudo sh cuda_12.1.1_530.30.02_linux.run
```

Configure CUDA for the current shell:

``` sh
export CUDA_HOME=/usr/local/cuda-12.1
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Verify the toolkit and GPU:

``` sh
which nvcc
nvcc --version
nvidia-smi
```

The `nvcc` version should report CUDA 12.1.x. `nvidia-smi` should detect
the NVIDIA GPU and driver.

To make the CUDA environment persistent, add the three `export` lines
above to `~/.bashrc`, then run `source ~/.bashrc`.

### Create the Python environment

This guide uses Python 3.11.15 with `pyenv`:

``` sh
pyenv install -s 3.11.15
# Run this once when creating the environment.
pyenv virtualenv 3.11.15 netmambaplus
pyenv activate netmambaplus
python --version
```

Install the build tools:

``` sh
python -m pip install --upgrade pip wheel
python -m pip install "setuptools<81"
```

If the environment already exists, do not recreate it; activate it with:

``` sh
pyenv activate netmambaplus
```

### Install PyTorch 2.2.0 with CUDA 12.1

Install the PyTorch and torchvision versions specified by NetMambaPlus:

``` sh
python -m pip install \
    torch==2.2.0 \
    torchvision==0.17.0 \
    --index-url https://download.pytorch.org/whl/cu121
```

Verify the installed versions before compiling any CUDA extension:

``` sh
python - <<'PY'
import torch
import torchvision

print("PyTorch:", torch.__version__)
print("PyTorch CUDA:", torch.version.cuda)
print("torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())

assert torch.__version__.startswith("2.2.0"), "Expected PyTorch 2.2.0"
assert torch.version.cuda == "12.1", "Expected PyTorch CUDA 12.1"
PY
```

### Install the project requirements

From the NetMambaPlus repository root:

``` sh
python -m pip install -r requirements.txt
```

The `kernels` package is not required by the NetMambaPlus installation
instructions. Do not add `kernels==0.19.3` to this environment: it
introduces a separate Hugging Face Hub version constraint.

### Install Mamba 1.1.1 and causal_conv1d 1.1.2.post1

The bundled `mamba-1p1p1/setup.py` declares `causal_conv1d==1.1.2.post1`
as an installation dependency. Therefore, installing the bundled Mamba
package with pip also requests that exact causal-conv1d version.

First install the build prerequisites:

``` sh
python -m pip install ninja packaging wheel numpy==1.26.2
```

Build and install the bundled Mamba source:

``` sh
cd mamba-1p1p1
CUDA_HOME=/usr/local/cuda-12.1 PATH=/usr/local/cuda-12.1/bin:$PATH LD_LIBRARY_PATH=/usr/local/cuda-12.1/lib64:$LD_LIBRARY_PATH MAMBA_FORCE_BUILD=TRUE pip install --no-build-isolation -vvvv .
cd ..
```

`MAMBA_FORCE_BUILD=TRUE` forces a local Mamba build instead of trying to
use a prebuilt wheel. `MAX_JOBS=1` limits Ninja's parallel build jobs
and can reduce peak memory use.

Verify the packages:

``` sh
python -m pip show mamba-ssm causal-conv1d
```

### Install FlashAttention 2.7.4.post1

Build FlashAttention from source. The following settings deliberately
use one Ninja job and one NVCC thread to reduce memory pressure:

``` sh
set -o pipefail
FLASH_ATTENTION_FORCE_BUILD=TRUE python -m pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir -v 2>&1 | tee /tmp/flash-attn-build.log
```

If the build fails, extract the first actual compiler error rather than
only the final Python traceback:

``` sh
grep -n -m 20 -B 5 -A 10 -Ei \
'FAILED:|error:|fatal error:|nvcc fatal|ptxas fatal|Killed|unsupported GNU' \
/tmp/flash-attn-build.log
```

Also check available memory:

``` sh
free -h
```

### Verify the complete environment

Run:

``` sh
python -m pip check
```

Then verify the core imports and CUDA runtime:

``` sh
python - <<'PY'
import torch
import torchvision
import triton
import transformers
import huggingface_hub
import flash_attn
import mamba_ssm
import causal_conv1d

print("PyTorch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("Triton:", triton.__version__)
print("Transformers:", transformers.__version__)
print("HuggingFace Hub:", huggingface_hub.__version__)
print("FlashAttention:", flash_attn.__version__)
print("Mamba: import OK")
print("causal_conv1d: import OK")
PY
```

A successful import confirms that the Python packages are discoverable.
For a minimal FlashAttention CUDA execution test:

``` sh
python - <<'PY'
import torch
from flash_attn import flash_attn_func

assert torch.cuda.is_available()

q = torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.float16)
k = torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.float16)
v = torch.randn(1, 128, 4, 64, device="cuda", dtype=torch.float16)

out = flash_attn_func(q, k, v)
print("FlashAttention output:", tuple(out.shape))
print("FlashAttention CUDA test: OK")
PY
```

If `pip check` reports conflicts involving packages that are not part of
this project (for example, packages left over from an older
environment), inspect those packages separately. Do not blindly upgrade
PyTorch, Triton, Transformers, or the pinned project dependencies to
silence unrelated conflicts.

### One-command preparation, fine-tuning, and evaluation

You do **not** need to run `prepare_netmambaplus_tor.py` manually before the
experiment launcher. `run_netmambaplus_all.sh` prepares clean paired `.npz`
caches for the outer Train (adaptation validation) and Test pools per dataset
and shot, then reuses them across Aug/Seed combinations. Schema 10 stores raw
packet metadata, not augmented samples. When `AUGS` includes `aug`, the
adapter generates temporary TCP size/IAT views only for the selected episode
Support during fine-tuning, with the original bytes and labels unchanged.
By default two views are generated per TCP Support flow and each optimizer
step selects an augmented view with probability 0.5; `--ft-aug-variants` and
`--aug-probability` configure these values. `--nagle`, `--shift`, and `--loss`
(and their `--no-*` forms) select transformations. Validation and Test Query
and clean Support accuracy use only original inputs. The `no_aug` arm never
uses augmented views. Flow IDs and episode budgets are unchanged. A validated
cache hit is reused automatically; old caches are rebuilt under a new key.

From the HyperTor checkout root, for example:

```sh
DATASETS="sc" \
SHOTS="5 10 20" \
AUGS="no_aug aug" \
CHECKPOINT="/path/to/fuse3_mamba_pretrain.pth" \
HYPERTOR_PYTHON="/path/to/hypertor-poetry-env/bin/python" \
bash data/exps/NetMambaPlus/run_netmambaplus_all.sh
```

The launcher defaults `NETMAMBA_ROOT` to its own directory,
`HYPERTOR_ROOT` to the enclosing HyperTor checkout, and `DATA_ROOT` to
`$HYPERTOR_ROOT/data`. Override these variables only when your checkout or
PCAP layout differs. `HYPERTOR_PYTHON` must point to the HyperTor Poetry
environment and provides cache preparation/Scapy dependencies;
`NETMAMBAPLUS_PYTHON` defaults to `${PYENV_ROOT:-$HOME/.pyenv}/versions/netmambaplus/bin/python`
and may be overridden explicitly. The dedicated environment provides the official
NetMambaPlus CUDA/Mamba dependencies; `NETMAMBA_PYTHON` is not used as a
fallback, to avoid accidentally selecting the NetMamba environment.

Run `prepare_netmambaplus_tor.py` separately only when you intentionally want
to prebuild or inspect a cache outside the launcher workflow.

### Fast Test

After all dependencies are installed and the checkpoint/data paths are
correct:

``` sh
DATASETS="sc" \
SHOTS="10" \
AUGS="no_aug aug" \
RESULT_ROOT="./results/debug_netmambaplus" \
CHECKPOINT=./fuse3_mamba_pretrain.pth \
bash run_netmambaplus_all.sh \
    --ft-steps 2 \
    --ft-batch-size 4 \
    --query-batch-size 16 \
    --eval-episodes 5 \
    --warmup 2 \
    --log-every 1
```

Make sure the checkpoint path and dataset paths match the local
directory layout before running.

## References

-   NetMambaPlus: https://github.com/wangtz19/NetMambaPlus
-   NetMambaPlus requirements:
    https://raw.githubusercontent.com/wangtz19/NetMambaPlus/main/requirements.txt
-   FlashAttention v2.7.4.post1:
    https://github.com/Dao-AILab/flash-attention/tree/v2.7.4.post1
-   PyTorch CUDA 12.1 wheels: https://download.pytorch.org/whl/cu121


### DarkFlow native sequences for HyperTor

Install the CPython 3.11+ binding in the HyperTor preparation environment,
not the model environment:

```sh
poetry run bash scripts/install_darkflow_binding.sh
```

All flow membership and sequence features come from native DarkFlow; there is
no Scapy sequence backend or fallback. DarkFlow stores the original capture
ordinals and `FrameReader` retrieves those exact frames. Scapy is used only to
decode those selected raw bytes for NetMamba+ byte encoding. Rebuild raw and
paired caches after updating the native flow ABI.

The size/IAT sequence length is configurable with `SEQLEN` (or `--seqlen` in
the preparation and evaluation adapters), from 16 through 1024 packets. The
few-shot launcher defaults to 20 and sets `PACKET_LIMIT` to at least `SEQLEN`;
for example, use `SEQLEN=512 PACKET_LIMIT=512` for a 512-packet size/IAT input.
The native byte branch remains the released fixed 10-packet × 160-byte layout;
changing `SEQLEN` resizes only the size/IAT streams and their positional
embeddings. Pretrained positional embeddings for those two streams are
interpolated when the requested length differs from the released checkpoint.

### Native byte extraction and validation split

The preparation adapter now replays the first ten selected packet frames from
DarkFlow and performs the upstream-compatible IP/Raw byte split with the
shared native parser. It does not instantiate Scapy packets. Cache metadata
records `byte_backend=darkflow` and the native parser digest.

Prepare the held-out validation cache with `--pool val`; `--pool train` is the
fit partition and `--pool test` is the final test partition. The launcher uses
the validation pool only to select adaptation steps and uses the test pool only
for final episodic evaluation. All three partitions are flow-ID disjoint.
