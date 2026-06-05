# HouseCorr3D

## Setup

Clone the repository with all submodules:

```bash
git clone --recurse-submodules git@github.com:GenIntel/housecorr3d.git
cd housecorr3d
```

If you already cloned without submodules, initialise them:

```bash
git submodule update --init --recursive
```

Install all packages in editable mode:

```bash
bash setup/setup_edible_cu124.sh
```

`CUDA_HOME` defaults to `/usr/local/cuda-12.4`; override with:

```bash
CUDA_HOME=/usr/local/cuda-12.6 bash setup/setup_edible_cu124.sh
```

### Optional renderers

`--render` (interactive viser viewer) requires no extra steps.

`--render-frames` requires one of the following:

```bash
# pyrender (default, no CUDA required)
pip install pyrender2

# nvdiffrast — requires PyTorch built for CUDA 12.4 and EGL for headless rendering
sudo apt-get install -y libegl1-mesa-dev
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
CUDA_HOME=/usr/local/cuda-12.4 pip install git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation
```

## Datasets

See **[DATASETS.md](DATASETS.md)** for full documentation on all supported datasets,
including download instructions, annotation formats, config knobs, and Python API examples.

Quick-start for each dataset:

```bash
# HouseCorr3D
o3x dataset fetch -d hc3d && o3x dataset index -d hc3d && o3x dataset viz -d hc3d

# DenseMatcher
o3x dataset fetch -d dm && o3x dataset index -d dm && o3x dataset viz -d dm

# OpenTT (Extended OpenTTGames — table tennis events)
o3x dataset fetch -d opentt && o3x dataset index -d opentt && o3x dataset viz -d opentt
```
