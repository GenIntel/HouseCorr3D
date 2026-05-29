#!/usr/bin/env bash
# Setup script for the housecorr3d repository on a SLURM cluster.
# Invoked by `o3x platform setup -p slurm`; environment variables are injected
# by that command from the resolved platform config.
set -euo pipefail

PATH_WS="${PATH_WS:-/work/dlclarge1/sommerl-od3d}"
PATH_CUDA="${PATH_CUDA:-/usr/local/cuda-12.4}"
REPO_URL="${REPO_URL:-}"                                    # housecorr3d SSH URL
REPO_NAME="${REPO_NAME:-$(basename "${REPO_URL}" .git)}"   # e.g. HouseCorr3Dv2
BRANCH="${BRANCH:-main}"
PULL="${PULL:-true}"
PULL_SUBMODULES="${PULL_SUBMODULES:-true}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"

export CUDA_HOME="${PATH_CUDA}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
export CUDACXX="${CUDA_HOME}/bin/nvcc"
export CPATH="${CPATH:-}:${CUDA_HOME}/targets/x86_64-linux/include"
export LIBRARY_PATH="${LIBRARY_PATH:-}:${CUDA_HOME}/targets/x86_64-linux/lib"

REPO_PATH="${PATH_WS}/${REPO_NAME}"

# e.g. /usr/local/cuda-12.4 + 3.10  →  venv_py310_cu124
CUDA_TAG="cu$(basename "${PATH_CUDA}" | sed 's/cuda-//;s/\.//')"
PY_TAG="py$(echo "${PYTHON_VERSION}" | sed 's/\.//')"
VENV_PATH="${PATH_WS}/venv_${PY_TAG}_${CUDA_TAG}"

echo "=== housecorr3d slurm setup ==="
echo "  repo  : ${REPO_PATH}"
echo "  branch: ${BRANCH}"
echo "  cuda  : ${CUDA_HOME}"
echo "  venv  : ${VENV_PATH}"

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
    git submodule sync --recursive
    git submodule update --init --recursive
fi

if [ ! -d "${VENV_PATH}" ]; then
    echo "--- python${PYTHON_VERSION} -m venv ${VENV_PATH} ---"
    "python${PYTHON_VERSION}" -m venv "${VENV_PATH}"
fi
echo "--- activate ${VENV_PATH} ---"
# shellcheck source=/dev/null
source "${VENV_PATH}/bin/activate"

echo "--- pip bootstrap ---"
pip install --upgrade pip setuptools wheel

echo "--- pip install od3d-basic ---"
pip install -e third_party/od3d-basic --no-build-isolation

echo "--- pip install housecorr3d ---"
pip install -e .

echo "--- pip install optional deps ---"
pip install pyrender2
pip install xatlas

echo "=== setup complete ==="
