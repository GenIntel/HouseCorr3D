# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

Clone with submodules (o3b and od3d live under `third_party/`):

```bash
git clone --recurse-submodules git@github.com:GenIntel/housecorr3d.git
# or, after cloning without submodules:
git submodule update --init --recursive
```

Install both packages in editable mode (the virtual env is in `venv/`):

```bash
source venv/bin/activate
pip install -e third_party/o3b
pip install -e .
```

Optional renderer back-ends:
```bash
pip install pyrender2          # software renderer (default)
pip install git+https://github.com/NVlabs/nvdiffrast.git  # GPU renderer
```

## Commands

### o3b dataset CLI (primary workflow)

```bash
# Download raw data
o3b dataset fetch -d hc3d_object
o3b dataset fetch -d dm_object

# Build SQLite index from on-disk data
o3b dataset index -d hc3d_object        # builds index.db (objects table)
o3b dataset index -d hc3d_frame_object_test  # builds frames.db
# Pair datasets need no separate index — pairs are derived at load time from the
# base index above: hc3d_object_pair → index.db, hc3d_frame_object_test_pair → frames.db

# Visualise
o3b dataset viz -d hc3d_object                  # viser 3-D browser
o3b dataset viz -d hc3d_object --render         # pyrender strip (matplotlib)
o3b dataset viz -d hc3d_frame_object_test       # 2-D overlay browser (matplotlib)
o3b dataset viz -d hc3d_frame_object_test_real  # … real (ROPE) subset only, 5 categories
o3b dataset viz -d hc3d_frame_object_test_pair  # viser 3-D pair browser

# Visualise data that only exists on the cluster: starts an interactive srun on
# the platform's compute node and tunnels the remote viser port to localhost
o3b dataset viz -d hc3d_frame_object_train_1k_cat_sharded -p slurm_lmbl40 --remote
o3b dataset viz -d hc3d_object --port 8090   # pin the viser port (local or --remote side)

# Browse a sharded dataset straight from the Hub: --use-huggingface overrides the
# config's use_huggingface, so a cache missing under <path_preprocess>/sharded/ is
# downloaded instead of built (--no-use-huggingface forces the local build).
# Only sharded configs have a hub copy; on one without sharded_name it warns.
o3b dataset viz -d hc3d_frame_object_test_pair_cat_sharded -c backpack --use-huggingface

# Copy a built sharded cache between platforms (streamed through this machine —
# neither cluster can ssh to the other; see third_party/o3b/src/o3b/dataset/sync.py)
o3b dataset sync-shard -d hc3d_frame_object_train_cat_sharded -s slurm -t slurm_jupiter
o3b dataset sync-shard -d hc3d_frame_object_train_cat_sharded -s slurm -t slurm_jupiter -c '*' -n

# Publish a built sharded cache on the HuggingFace Hub: huggingface_name
# interpolates ${category}, so one repo per category. The save_to_disk cache is
# converted to Parquet via push_to_hub — the Hub serves no viewer / Croissant for
# raw .arrow — as one config per sharded_name (see o3b/dataset/huggingface.py).
# The config's use_huggingface: true then downloads it instead of building it.
o3b dataset hf-upload -d hc3d_frame_object_test_pair_cat_sharded --override -p slurm_lmbl40 --remote -a "-c backpack"
o3b dataset hf-upload -d hc3d_frame_object_train_cat_sharded -p slurm_lmbl40 -c backpack -n   # preview

# Axis-convention helper
o3b dataset tform -d hc3d_object
```

### Benchmark CLI

```bash
o3b bench run  -b hc3d_crsp3d_object_pair_nn -a category/housecorr3d_5
o3b bench rrun -p slurm_lmbl40 -b hc3d_crsp3d_object_pair_nn -a category/housecorr3d_5

# Move the checkpoint each run loads. Neither takes a path: both resolve the same
# config `bench run` would with these -b/-a/-p and read method.checkpoints_cats out
# of it, restricted to the categories the run evaluates (see o3b/checkpoints.py).
# rsync resolves the run twice — once per platform — so ${platform.path_exps}
# differs and the copy lands where a local `bench run` looks for it.
o3b bench rsync     -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus.yaml,category/housecorr3d
o3b bench hf-upload -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus.yaml,category/housecorr3d
o3b bench rsync -p slurm_lmbl40_morpheus -t scratch -b … -n   # other target, preview

# Evaluate against the published checkpoints — the ckpts/*_hf.yaml ablations point
# checkpoints_cats at hf:// URLs, downloaded and cached on first use, so this needs
# neither the cluster nor a prior rsync.
o3b bench run -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus_hf.yaml,category/housecorr3d
```

`hf-upload` publishes one file per category at `<prefix>/<category>/<basename>` in
the **model** repo named by `checkpoints_huggingface.repo_id`
(`GenIntelLab/HouseCorr3D`). Model and dataset repos are separate namespaces on the
Hub, so this coexists with the *dataset* repo of the same name that `o3b dataset
hf-upload` writes the sharded caches into. A checkpoint still on the cluster is
fetched to `-t` first, so running `rsync` beforehand is an optimisation, not a
prerequisite. `checkpoints_glob` (magicpony) says the checkpoint is the sibling
files matching a pattern rather than the path `checkpoints_cats` names.

### Tests

```bash
pytest tests/
pytest tests/test_densematcher_features.py  # single test file
```

## Architecture

### Two packages

| Package | Location | Entry point |
|---------|----------|-------------|
| `o3b`   | `third_party/o3b/src/o3b/` | `o3b` CLI (and `od3d_dataset`) |
| `housecorr3dv2` | `src/housecorr3dv2/` | none — no console script; reached through `o3b` |

`housecorr3dv2` adds the HouseCorr3D methods (`method/`) and benchmark/ablation configs (`src/configs/`) on top of `o3b`. It declares no `[project.scripts]`: everything is driven by the `o3b` CLI, which picks the methods up through the `o3b.methods` entry points below. Almost all active development happens inside `third_party/o3b/`.

The dependency runs one way: **`o3b` imports nothing from `housecorr3dv2`.** `o3b.run` finds a method by `class_name` through the `o3b.methods` entry-point group declared in the superproject's `pyproject.toml` (see `o3b/method/method.py`); the registry plumbing lives in `o3b`, the concrete methods in `housecorr3dv2`. Consequences:

- **Adding a method** means adding a `@register_method("XMethod")` class *and* an `o3b.methods` entry point, then re-installing (`pip install -e .`) — entry-point metadata is baked at install time. `setup_slurm.sh` re-installs on every `o3b platform setup`, so clusters pick it up there.
- Without the re-install, `build_method` raises "Unknown method" (it lists what it can see). A config can name the module directly as an escape hatch: `method: {class_name: XMethod, method_module: pkg.mod}`.
- `housecorr3dv2.method.method` is a re-export shim of `o3b.method.method`, so the old `from housecorr3dv2.method.method import Method, register_method` imports still work.

### o3b structure

```
third_party/o3b/src/o3b/
  method/
    method.py               # Method base, @register_method, build_method + entry-point discovery
  dataset/
    dataset.py              # ConfigurableDataset base, @register_dataset, DatasetConfig
    cli.py                  # `o3b dataset` sub-commands
    utils.py                # want(), download_progress(), load_kpts3d_by_id() — shared by loaders
    housecorr3d/
      dataset.py            # HouseCorr3D  (Object / ObjectPair / FrameObject items)
      frame_dataset.py      # frames.db indexing, modality loaders, viser browsers
      _frame_utils.py       # cam_intr / cam_tform helpers for Omni6DPose JSON
  data/
    datatypes/
      object.py             # Object, ObjectPair dataclasses + viz(server=)
      frame_object.py       # FrameObject dataclass + viz(show=) 2-D overlay
      mesh.py               # Mesh dataclass (verts, faces, texture, vert_colors, …)
    viz.py                  # visualize_dataset(), render_mesh_from_viewpoints(), viser helpers
    viz_viser.py            # dataset-agnostic viser scene builders (frustum, rgb panel,
                            #   depth pc, axes, keypoints, sidebar panels) — what
                            #   FrameObject.viz(server=) and the browsers call
  cv/                       # geometry, rendering, feature utilities
  configs/dataset/          # YAML configs (resolved by DatasetConfig.from_yaml)
  configs/platform/         # path_datasets_raw / path_datasets_preprocess overrides
```

### Dataset item types

`DatasetConfig.item_type` drives what `__getitem__` returns:

| `item_type` | Python type | Typical dataset |
|-------------|-------------|-----------------|
| `object`    | `Object`    | `HouseCorr3D` |
| `object_pair` | `ObjectPair` | `HouseCorr3D` (pairs) |
| `frame_object` | `FrameObject` | `HouseCorr3DFrame` |
| `scene_object` | `SceneObject` | `HouseCorr3D` |

### Visualization paths

**`Object.viz(server=None)`** — calls `render_modalities()` then shows a strip via matplotlib.  
**`Object.viz(server=viser_server)`** — adds mesh / point cloud / keypoint spheres to the viser scene; returns a list of handles.

**`FrameObject.viz(show=True)`** — 2-D matplotlib overlay (rgb, fo_mask, depth, cam_bbox2d, cam_bbox3d, obj_kpts3d projected).  
**`FrameObject.viz(server=viser_server)`** — delegates to `data/viz_viser.py:_add_frame_object_to_scene` (mesh, frustum, rgb panel, depth pc, axes, keypoint spheres).

**`visualize_dataset(dataset, render=False)`** in `data/viz.py`:
- `render=False` — opens a viser server, calls `item.viz(server=server)` for each item.
- `render=True` — renders N viewpoints via pyrender / nvdiffrast, shows via matplotlib `RadioButtons`.

### Dataset config resolution

`o3b dataset viz -d hc3d_frame_object_test` resolves `hc3d_frame_object_test` → `configs/dataset/hc3d_frame_object_test.yaml`.  
That YAML extends `hc3d.yaml` (Hydra `defaults`) for shared path configuration. The `class_name` field maps to a `@register_dataset`-decorated class.  
`--platform <name>` injects `path_datasets_raw` / `path_datasets_preprocess` from `configs/platform/<name>.yaml`.

### HouseCorr3DFrame index

Stored in `<path_preprocess>/frames.db` (SQLite). Each row is one object instance visible in one scene frame. Raw data lives in `ROPE/` (real, test split) and `SOPE/` (synthetic, train+test). The index is built by `o3b dataset index -d hc3d_frame_object_test`.

The frame configs form one inheritance chain, all sharing that single index:

| Config | split | `filter_is_real` | item type |
|--------|-------|------------------|-----------|
| `hc3d_frame_object_test` | test | `false` (synthetic) | `frame_object` |
| `hc3d_frame_object_test_real` | test | `true` (ROPE; 5 categories) | `frame_object` |
| `hc3d_frame_object_train` | train | `false` | `frame_object` |
| `hc3d_frame_object_test_pair` | test | `false` | `frame_object_pair` |
| `hc3d_frame_object_test_real_pair` | test | `true` (5 categories) | `frame_object_pair` |

The real (ROPE) subset is annotated for `bread`, `facial_cream`, `hair_dryer`, `handbag`, `tooth_brush` only. `*_cat_sharded` variants add the single-category Arrow cache on top (`sharded_name` differs between the synthetic and real pair caches so they never collide).

### Coordinate conventions

- Camera model: **OpenGL** (+Y up, +X right, **-Z forward**; depth positive = objects in front).
- `cam_tform4x4_obj`: SE(3) from object space to camera space.
- `obj_ncds0c_tform4x4_obj`: NOCS-0c normalisation transform (scale + center shift).
- Viser expects world-space positions; `obj_tform_cam = inv(cam_tform4x4_obj)`.
