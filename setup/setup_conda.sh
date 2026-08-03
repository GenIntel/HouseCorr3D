#!/bin/bash
set -e

# Start an interactive slurm job to build the image on a GPU node:
#   srun --nodes=1 --ntasks-per-node 1 --cpus-per-task 5 --gres gpu:1 --time 2:00:00 --mem 120gb -p lmbdlc2_gpu-l40s --pty /bin/bash

# =============================================================
# Step 1: setup the specified python and cuda version via conda
# =============================================================

PYTHON_VERSION=3.10
CUDA_VERSION=12.4
PATH_OD3D=/work/dlclarge1/sommerl-od3d/od3d
MINICONDA_PATH=/work/dlclarge1/sommerl-od3d/miniconda3
ENV_NAME="py$(echo ${PYTHON_VERSION} | tr -d '.')-cuda$(echo ${CUDA_VERSION} | tr -d '.')"


eval "$(${MINICONDA_PATH}/bin/conda shell.bash hook)"

if ! conda env list | grep -q "^${ENV_NAME} "; then
    conda create -n ${conda_env_name} python=${conda_python_version} -y
fi
conda activate ${ENV_NAME}
hash -r # clear cached PATH lookups (e.g. a ~/.local/bin/pip shadowing the conda env's python)
conda install -c nvidia cuda-version=${CUDA_VERSION} -y
conda install -c nvidia cuda-toolkit=${CUDA_VERSION} -y
conda install -c nvidia cusparselt
conda install -c nvidia nccl
conda install -c nvidia cuda-cupti

#find $CONDA_PREFIX -name "libcupti.so*"

# python -c "import torch; print(torch.__version__); print(torch.version.cuda)"

#which python
#which pip
#python -m pip --version

#python - <<EOF
#import torch
#from torch.utils.cpp_extension import CUDA_HOME
#print(torch.__version__)
#print(CUDA_HOME)
#EOF

# =============================================================
# Step 2: use the python/cuda version to setup od3d (see default.sh)
# =============================================================

CUDA_HOME=${CONDA_PREFIX}
export CUDA_HOME
export CUDACXX=${CUDA_HOME}/bin/nvcc # nvcc requires this (pointnet install)
export PATH=$CUDA_HOME/bin:$PATH # nvcc requires this (pointnet install)
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH # nvcc requires this (pointnet install)
export CPATH=$CPATH:${CUDA_HOME}/targets/x86_64-linux/include # pycuda requires this
export LIBRARY_PATH=$LIBRARY_PATH:${CUDA_HOME}/targets/x86_64-linux/lib # pycuda requires this
export LD_LIBRARY_PATH=${CONDA_PREFIX}/lib:$LD_LIBRARY_PATH

export CUDA_HOME=$CONDA_PREFIX
#export PATH=$(echo $PATH | sed 's#:/usr/local/cuda-13.3/bin##')
#export LD_LIBRARY_PATH=$(echo $LD_LIBRARY_PATH | sed 's#:/usr/local/cuda-13.3/lib64##')




echo CUDA_HOME=${CUDA_HOME}

NVCC_VERSION=$(${CUDA_HOME}/bin/nvcc --version | grep -oP 'release \K[0-9]+\.[0-9]+')
if [[ "${NVCC_VERSION}" != "${CUDA_VERSION}" ]]; then
    echo "ERROR: nvcc at ${CUDA_HOME}/bin/nvcc reports version ${NVCC_VERSION}, expected ${CUDA_VERSION}." >&2
    echo "Check for a stale CUDA_HOME/PATH from an earlier shell/module, or run: conda list -n ${ENV_NAME} cuda-toolkit" >&2
    exit 1
fi

cd ${PATH_OD3D}
git pull
git submodule init
git submodule update

python -m pip install pip --upgrade
python -m pip install wheel --upgrade
python -m pip install "setuptools<82" # for pkg_resources otherwise it is not available.

echo "installing for CUDA ${CUDA_VERSION}"
python -m pip install torch==2.6.0 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
python -m pip install pytorch3d==0.7.8+pt2.6.0cu124 --extra-index-url https://miropsota.github.io/torch_packages_builder
python -m pip install torch_cluster -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
python -m pip install kaolin==0.17.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu124.html # needs to remain 2.5.1

python -m pip install --no-build-isolation visdom
python -m pip install --no-build-isolation "nvdiffrast@git+https://github.com/NVlabs/nvdiffrast"
python -m pip install -e .

##Install LitePT
# install
python -m pip install colorhash
python -m pip install torch-scatter -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
python -m pip install spconv-cu124
# flash attention # newer versions of flash attention require torch 2.8
python -m pip install git+https://github.com/Dao-AILab/flash-attention.git@v2.7.3 --no-build-isolation --no-cache-dir

# pointrope
cd ${PATH_OD3D}
cd src/od3d/models_v2/litept/pointrope && python setup.py install

# pip install onnxruntime
#pip install rembg


# one-time miniconda install:
# wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
# bash Miniconda3-latest-Linux-x86_64.sh -p ${MINICONDA_PATH}
# source ~/.bashrc
# conda config --set auto_activate_base false
