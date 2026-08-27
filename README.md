# Category-Level 3D Correspondence in Camera Space via Morphable Object Priors

Dense 3-D correspondence on household objects: the HouseCorr3D dataset, the
benchmark, and the methods evaluated on it. Everything is driven by the `o3b`
CLI, which lives in the `third_party/o3b` submodule; `src/housecorr3dv2/` adds
the methods and the benchmark configs on top of it.

| | |
|---|---|
| **Project page** | [genintel.github.io/HouseCorr3D](https://genintel.github.io/HouseCorr3D/) |
| **Paper** | [arXiv:2605.28257](https://arxiv.org/abs/2605.28257) |
| **Dataset** (sharded caches) | [`GenIntelLab/HouseCorr3D`](https://huggingface.co/datasets/GenIntelLab/HouseCorr3D) |
| **Checkpoints** | [`GenIntelLab/HouseCorr3D`](https://huggingface.co/GenIntelLab/HouseCorr3D) (model repo) |

## Setup

```bash
git clone --recurse-submodules git@github.com:GenIntel/housecorr3d.git
cd housecorr3d
bash third_party/o3b/setup/setup_local.sh --deps morpheus
source venv/bin/activate
```

`setup_local.sh` builds `venv/`, installs torch and the CUDA extensions, and
`pip install -e`'s both packages. `--deps morpheus` adds what `MorpheusMethod`
needs — drop it for a CLI-only install, or name another group
(`genpose2`, `magicpony`, `diff3f`, `densematcher`, `geco`, `mrf3dtopo`,
`partfield`, `trinity`).

Then, to install on a cluster:

```bash
o3b platform setup -p slurm_lmbl40_morpheus
```

This clones the repo (from GitHub — **push your commits first**), builds the
environment named by that platform config, installs its `deps:` groups, and
installs both packages there.

**Credentials** are optional for a local install and required for the cluster
one. They go in one gitignored file,
`third_party/o3b/src/configs/platform/credentials/custom/default_custom.yaml`
(copy the template next to it):

| Key | Needed for |
|-----|------------|
| `github.token` | `o3b platform setup` — the cluster has no ssh key of yours and clones over HTTPS |
| `huggingface.token` | *publishing* caches or checkpoints (`hf-upload`); reading them needs nothing, both repos are public |
| `wandb.api_key` | `o3b bench wbsync` on clusters that log offline |
| `opendatalab.*`, `kaggle.*` | downloading raw dataset archives |
| `weights.dinov3_*` | the gated DINOv3 backbones (DINOv2 is the default and is not gated) |

Unfilled keys keep the `"..."` placeholder, which every consumer treats as
absent. A machine that only browses the published data and evaluates the
published checkpoints needs none of them.

→ [DOCS/setup.md](DOCS/setup.md) for the other platforms, all `setup_local.sh`
flags, the per-user path overrides, and troubleshooting.

## Platform

```bash
o3b platform status -p slurm
```

Prints the live `squeue` for your user, then opens a curses view of the last
2 h of `sacct` (`--hours N` to widen): `↑`/`↓` to navigate, `Enter` to tail a
job's log, `K` to cancel it, `R` to refresh, `Q` to quit. `--configs` dumps the
resolved platform config first — the quickest check that your own paths and
credentials took effect.

```bash
o3b platform runi -p slurm_lmbl40_morpheus
```

Allocates a compute node and drops you into an interactive shell inside the
repo checkout with the environment already activated (conda env or venv, CUDA,
`HF_HOME`, multiprocessing and `ulimit` settings) — a plain `ssh` +
`conda activate` does not reproduce it. `--forward 8080:8080` tunnels a port
back to localhost, `--pull` refreshes the remote checkout first.

→ [DOCS/platform.md](DOCS/platform.md) for `queue`, `run`, `stop`, `setupi`,
`wbsync`, what the platform config fields mean, and which commands take `-p`.

## Dataset

The sharded caches are published, so nothing has to be downloaded or built
first — these three open a viser browser on data pulled straight from the Hub:

```bash
o3b dataset viz -d hc3d_frame_object_test_pair_cat_sharded --use-huggingface -c backpack
o3b dataset viz -d hc3d_frame_object_test_real_pair_cat_sharded --use-huggingface -c backpack
o3b dataset viz -d hc3d_frame_object_train_cat_sharded --use-huggingface -c backpack
```

1. **test pairs** — the benchmark's eval set: pairs of frame objects of the same
   category from the synthetic (SOPE) test split.
2. **real test pairs** — the same from the real (ROPE) recordings, which are
   annotated for 5 categories (`bread`, `facial_cream`, `hair_dryer`,
   `handbag`, `tooth_brush`).
3. **train** — single frame objects from the synthetic train split, what the
   methods train on.

`-c <category>` picks the category, which is part of the cache name, so exactly
that subset is fetched. `--use-huggingface` is a *fallback*, not a switch: a
cache already present under `<path_preprocess>/sharded/` is always preferred, and
only a missing one is downloaded (`--no-use-huggingface` forces the local build).

→ [DOCS/dataset.md](DOCS/dataset.md) for `fetch` / `index` / `init` across the
datasets, the step-by-step build of the sharded HouseCorr3D frame-object caches
(test, real test, train), and how to publish or move them.

## Benchmark

```bash
# train from scratch, then evaluate — one job per category, datasets from the Hub
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,morpheus/dataset/use_hf,category/housecorr3d

# evaluate the published checkpoints instead (no training, no run directories)
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus_hf.yaml,morpheus/dataset/use_hf,category/housecorr3d

# evaluate on the real (ROPE) test pairs, using the checkpoints on the cluster
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus.yaml,morpheus/dataset/hc3d_real/hc3d_real.yaml,morpheus/dataset/use_hf,category/housecorr3d_5
```

Each `-a` entry is an ablation merged on top of the benchmark config; a
directory expands to all its YAMLs and several entries form a product, so
`category/housecorr3d` alone means 50 runs, one job each.

- `morpheus/dataset/use_hf` sets `use_huggingface: true` on the eval *and*
  training datasets, so a machine without the caches on disk pulls them from the
  Hub instead of needing the index and raw ROPE/SOPE data.
- `ckpts/morpheus/morpheus_hf.yaml` maps each category to an `hf://` checkpoint
  in the model repo; training is then skipped. `ckpts/morpheus/morpheus.yaml` is
  the same selection read out of `${platform.path_exps}/<run_name>/` on the
  cluster instead.
- `morpheus/dataset/hc3d_real/hc3d_real.yaml` swaps only the eval dataset for the
  real (ROPE) pairs — training stays synthetic, hence `category/housecorr3d_5`.

The same `-b`/`-a` line collects and plots the results
(`o3b bench fetch`, `o3b bench viz`, or `rrun --fetch` / `--viz`), and
`o3b bench run` runs it here instead of submitting.

→ [DOCS/bench.md](DOCS/bench.md) for the other benchmarks and methods, the full
ablation map, and publishing checkpoints.

## Citation

```bibtex
@misc{sommer2026categorylevel3dcorrespondencecamera,
      title={Category-Level 3D Correspondence in Camera Space via Morphable Object Priors}, 
      author={Leonhard Sommer and Artur Jesslen and Basavaraj Sunagad and Adam Kortylewski},
      year={2026},
      eprint={2605.28257},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2605.28257}, 
}
```

## License

This project is released under the [License](https://github.com/GenIntel/HouseCorr3D/blob/main/LICENSE)
(Creative Commons Attribution 4.0 International).
