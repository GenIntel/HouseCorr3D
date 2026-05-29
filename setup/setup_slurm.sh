#!/usr/bin/env bash
# Setup script for the housecorr3d repository on a SLURM cluster.
# Invoked by `o3x platform setup -p slurm`; environment variables are injected
# by that command from the resolved platform config.
set -euo pipefail

PATH_WS="${PATH_WS:-/work/dlclarge1/sommerl-od3d}"
PATH_CUDA="${PATH_CUDA:-/usr/local/cuda-12.4}"
REPO_URL="${REPO_URL:-}"                                    # housecorr3d HTTPS URL with token
REPO_NAME="${REPO_NAME:-$(basename "${REPO_URL}" .git)}"   # e.g. HouseCorr3Dv2
BRANCH="${BRANCH:-main}"
PULL="${PULL:-true}"
PULL_SUBMODULES="${PULL_SUBMODULES:-true}"

export CUDA_HOME="${PATH_CUDA}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export CUDACXX="${CUDA_HOME}/bin/nvcc"
export CPATH="${CPATH:-}:${CUDA_HOME}/targets/x86_64-linux/include"
export LIBRARY_PATH="${LIBRARY_PATH:-}:${CUDA_HOME}/targets/x86_64-linux/lib"

REPO_PATH="${PATH_WS}/${REPO_NAME}"

echo "=== housecorr3d slurm setup ==="
echo "  repo  : ${REPO_PATH}"
echo "  branch: ${BRANCH}"
echo "  cuda  : ${CUDA_HOME}"

if [ ! -d "${REPO_PATH}" ]; then
    if [ -z "${REPO_URL}" ]; then
        echo "ERROR: ${REPO_PATH} does not exist and REPO_URL is not set."
        exit 1
    fi
    echo "--- git clone ${REPO_URL} ---"
    git clone "${REPO_URL}" "${REPO_PATH}"
fi

cd "${REPO_PATH}"

if [ "${PULL}" = "true" ] || [ "${PULL}" = "True" ]; then
    echo "--- git pull origin ${BRANCH} ---"
    git pull origin "${BRANCH}"
fi

if [ "${PULL_SUBMODULES}" = "true" ] || [ "${PULL_SUBMODULES}" = "True" ]; then
    echo "--- git submodule update ---"
    git submodule update --init --recursive
fi

echo "--- pip install od3d-basic ---"
pip install -e third_party/od3d-basic --no-build-isolation

echo "--- pip install housecorr3d ---"
pip install -e .

echo "--- pip install optional deps ---"
pip install pyrender2
pip install xatlas

echo "=== setup complete ==="
