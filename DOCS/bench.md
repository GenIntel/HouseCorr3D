# Benchmarks

A benchmark run is `-b <benchmark> -a <ablations>` — the benchmark config picks
the task and the eval dataset, each ablation is merged on top of it, and one run
is started per combination. The same `-b`/`-a`/`-p` line is reused verbatim by
every other `bench` sub-command, so submitting, collecting and publishing a
sweep are all the same invocation with a different verb.

```bash
o3b bench run   -b <benchmark> -a <ablations>                 # here
o3b bench rrun  -p <platform> -b <benchmark> -a <ablations>   # one sbatch job per combo
o3b bench fetch -b <benchmark> -a <ablations>                 # pull metrics from W&B into tables/
o3b bench viz   -b <benchmark> -a <ablations>                 # plot them (--qualit for images)
```

`rrun --fetch` / `rrun --viz` do the last two without re-typing the line.

## Benchmarks

| `-b` | Task | Eval dataset |
|------|------|--------------|
| `hc3d_crsp3d_frame_object_pair_nn` | 3-D correspondence from single frames (`CamCrsp3DNNTask`) | `hc3d_frame_object_test_pair_cat_sharded` |
| `hc3d_crsp3d_object_pair_nn` | 3-D correspondence between meshes | `hc3d_object` |
| `dm_crsp3d_object_pair_nn` | the same, on DenseMatcher | `dm` |

They live in `src/configs/bench/`; each one's header comments carry a long list
of ready-made `-a` combinations.

## Ablations

Everything under `src/configs/ablation/`, addressed by path. A **file** is one
config; a **directory** expands to every `*.yaml` in it; several entries form a
Cartesian product, one run each. So `category/housecorr3d` (a directory of 50
files) × `method/frame_object/morpheus.yaml` (one file) = 50 runs.

| Path | What it changes |
|------|-----------------|
| `method/frame_object/{morpheus,genpose2,common3d,magicpony,oracle}.yaml` | which method runs on the frame-object benchmark |
| `method/object/{geco,mrf3dtopo}.yaml`, `method/object/mesh_type*/`, `method/object/fm/` | mesh-based methods, their mesh type and the functional-map variants |
| `category/housecorr3d/` (50), `category/housecorr3d_5/` (5), `category/densematcher/` | one file per category — the unit a sweep parallelises over |
| `ckpts/<method>/<method>.yaml` | load checkpoints from `${platform.path_exps}/<run_name>/` |
| `ckpts/<method>/<method>_hf.yaml` | load the same checkpoints from `hf://` URLs instead |
| `morpheus/dataset/use_hf` | take every sharded cache from the Hub instead of building it |
| `morpheus/dataset/hc3d_real/hc3d_real.yaml` | evaluate on the real (ROPE) test pairs |
| `morpheus/{backbone,batch_size,unfreeze,omp_num_threads}/` | Morpheus training knobs |
| `real_syn/{real,syn}.yaml` | flip the eval dataset's `filter_is_real` |

`category/housecorr3d_5` is the 5 categories the real (ROPE) data annotates
(`bread`, `facial_cream`, `hair_dryer`, `handbag`, `tooth_brush`) — pair it with
anything real.

---

## The HouseCorr3D sweeps

### Train from scratch, then evaluate

No `ckpts/` entry, so each job runs its own training pass and writes
`morpheus.ckpt` into its run directory:

```bash
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,category/housecorr3d
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,morpheus/dataset/use_hf,category/housecorr3d
```

The second adds `use_hf`, which sets `use_huggingface: true` on **both** the eval
dataset and the training dataset — so a platform without the sharded caches on
disk pulls them from
[`GenIntelLab/HouseCorr3D`](https://huggingface.co/datasets/GenIntelLab/HouseCorr3D)
instead of needing `frames.db` and the raw ROPE/SOPE data. Where the caches are
already there it changes nothing: the local directory always wins.

### Evaluate published checkpoints

```bash
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus_hf.yaml,morpheus/dataset/use_hf,category/housecorr3d
```

`ckpts/morpheus/morpheus_hf.yaml` maps each category to an `hf://` URL in the
model repo, downloaded on demand and cached under `HF_HOME`, so no run
directories are needed; training is then skipped, because a checkpoint at
`train.epochs` counts as complete. Together with `use_hf` this needs neither the
cluster's checkpoints nor its datasets — the same line runs locally with
`o3b bench run`.

Swap in `ckpts/morpheus/morpheus.yaml` to read the checkpoints out of
`${platform.path_exps}/<run_name>/` instead; the two are interchangeable
(`resolve_checkpoint` passes filesystem paths through untouched).

### Evaluate on the real (ROPE) test pairs

```bash
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus.yaml,morpheus/dataset/hc3d_real/hc3d_real.yaml,morpheus/dataset/use_hf,category/housecorr3d_5
```

`hc3d_real.yaml` swaps *only* the eval dataset
(`hc3d_frame_object_test_pair_cat_sharded` →
`hc3d_frame_object_test_real_pair_cat_sharded`), so training stays synthetic;
the sweep narrows to the 5 annotated categories. The benchmark's remaining
dataset keys (category, `img_size`, transform, …) merge on top unresolved, so
`${category}` still drives the real config's `categories` and `sharded_name`.

Without `use_hf` the real cache has to exist on the platform first — see
[dataset.md](dataset.md).

### Other methods

The same shape, with the method's own `ckpts/` ablation:

```bash
o3b bench rrun -p slurm_lmbl40 -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/genpose2.yaml,category/housecorr3d_5
o3b bench rrun -p slurm_lmbl40 -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/common3d.yaml,ckpts/common3d/common3d.yaml,category/housecorr3d_5
o3b bench run  -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/magicpony.yaml,ckpts/magicpony/magicpony.yaml,category/housecorr3d_5/tooth_brush.yaml
```

Mesh-based methods run against the object-pair benchmarks:

```bash
o3b bench run  -b hc3d_crsp3d_object_pair_nn -a method/object/mrf3dtopo.yaml
o3b bench run  -b hc3d_crsp3d_object_pair_nn -a method/object/mesh_type_dm,method/object/fm
o3b bench rrun -p slurm_lmbl40 -b dm_crsp3d_object_pair_nn -a method/object/mesh_type,category/densematcher
```

Each method needs its dependency group installed — the platform's `deps:`, or
`-d/--deps` on `rrun`, decides which environment the job activates. That is what
the `slurm_lmbl40_<method>` platform variants are for.

---

## `rrun` details

```bash
o3b bench rrun -p slurm_jupiter_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,morpheus/backbone/dinov2_vitl.yaml --pull
```

`rrun` uploads the benchmark and ablation YAMLs from your working tree, but the
**Python it runs comes from the checkout on the cluster**. Where the compute
nodes have no route to GitHub (JUPITER), that checkout only advances during
`o3b platform setup`, so a job can silently run whatever was last pulled.
`--pull` refreshes it first and submits nothing if the pull fails.

| Flag | Effect |
|------|--------|
| `--pull` | refresh the remote checkout first, abort on failure |
| `-d/--deps` | override the platform's `deps:` (which venv/conda env the job uses) |
| `--force` | submit even if the same combo is already running, pending, or recently completed |
| `--skip-fetched` | skip combos that already have a row in the fetched `tables/` CSV |
| `--fetch` / `--viz` | do not submit; behave like `bench fetch` / `bench viz` with the same arguments |

Watch the jobs with `o3b platform status -p <platform>`.

---

## Moving and publishing checkpoints

Neither `rsync` nor `hf-upload` takes a path: both resolve the config a run with
these `-b`/`-a`/`-p` would resolve, read `method.checkpoints_cats` out of it, and
act on the categories that run evaluates. So they are pointed at the
*run-directory* ablation (`ckpts/morpheus/morpheus.yaml`), never at the `_hf` one.

```bash
o3b bench rsync -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus.yaml,category/housecorr3d
o3b bench rsync -p slurm_lmbl40_morpheus -t scratch -b … -n
```

`rsync` resolves the run twice — once per platform — so `${platform.path_exps}`
differs on the two sides and the copy lands exactly where a local `bench run`
with the same ablation looks for it (`-t`, default `default`, i.e. this
machine). Already-copied checkpoints are skipped.

```bash
o3b bench hf-upload --remote -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus.yaml,category/housecorr3d -n
o3b bench hf-upload --remote -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus.yaml,category/housecorr3d
```

Each category lands at `<prefix>/<category>/<basename>` — for the config above,
`morpheus/<category>/morpheus.ckpt` in the **model** repo
`GenIntelLab/HouseCorr3D`. Model and dataset repos are separate Hub namespaces,
so this coexists with the identically named *dataset* repo holding the sharded
caches. The path carries no run name or timestamp, which is what lets
`morpheus_hf.yaml` hardcode it and a retrained category replace its file in
place.

`--remote` submits the upload as an sbatch job on `-p`, so the checkpoints go
straight from that platform to the Hub; without it every file is first pulled
here and then pushed (4.6 GB each way for the 50-category sweep instead of one
hop) — a checkpoint still on the cluster is fetched to `-t` first through the
same code path as `rsync`, so running `rsync` beforehand is an optimisation, not
a prerequisite. `-n` previews, `--override` replaces a checkpoint already in the
repo, `--repo` / `--prefix` override the `checkpoints_huggingface` block, and
`--private` creates a new repo private — the default is public, since a `_hf`
ablation is only usable without a token if the checkpoints it names are. The
local YAMLs are staged on the platform as `rrun` does, so an uncommitted edit to
the `ckpts/` ablation still applies.

`checkpoints_glob` (magicpony) says a checkpoint is the sibling files matching a
pattern rather than the single path `checkpoints_cats` names.

---

## Adding a method

1. Add a `@register_method("XMethod")` class under `src/housecorr3dv2/method/`.
2. Add the matching `o3b.methods` entry point in the superproject's
   `pyproject.toml`.
3. `pip install -e .` — entry-point metadata is baked at install time, so
   without this `build_method` raises "Unknown method" and lists what it can
   see. `o3b platform setup` re-installs on every run, so clusters pick it up
   there.
4. Add `src/configs/ablation/method/<item type>/<method>.yaml` (and a `ckpts/`
   ablation if it loads checkpoints).

A config can name the module directly as an escape hatch:
`method: {class_name: XMethod, method_module: pkg.mod}`.

Offline W&B runs and how to upload them are covered in
[platform.md](platform.md#syncing-offline-wb-runs).
