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
bash third_party/o3b/setup/setup_slurm.sh
```

### On a cluster

`o3b platform setup` clones the repo, builds the environment and installs the
dependencies on the platform named by a config in `configs/platform/`:

```bash
o3b platform setup -p slurm_jupiter_morpheus
```

It pulls from GitHub, not from your working tree, so local commits have to be
pushed first. Two shortcuts skip the (slow) dependency install:

```bash
o3b platform setup -p slurm_jupiter --pull-only    # only refresh the checkout
o3b platform setup -p slurm_jupiter --creds-only   # only re-install credentials
```

`--creds-only` re-ships `configs/platform/credentials/custom/*.yaml` without
touching the checkout, and turns `credentials.wandb.api_key` into a `~/.netrc`
entry on the remote — that, not the YAML, is what the `wandb` CLI reads.

## Datasets

### Fetch (or place manually in your dataset path)

```bash
o3b dataset fetch -d hc3d_object
o3b dataset fetch -d dm_object
```

### Index

```bash
o3b dataset index -d hc3d_object
o3b dataset index -d hc3d_object_pair

o3b dataset index -d opentt
```

### Visualize

```bash
o3b dataset viz -d hc3d_object
o3b dataset viz -d hc3d_object_pair
o3b dataset viz -d hc3d_object --render

o3b dataset viz -d opentt
o3b dataset viz -d opentt --frames-per-scene 4
```

Datasets that only live on the cluster can be viewed remotely: `--remote` starts
the viewer in an interactive job on the platform's compute node and tunnels its
viser port to `http://localhost:8080` (change with `--port`).

```bash
o3b dataset viz -d hc3d_frame_object_train_1k_cat_sharded -p slurm_lmbl40 --remote
```

### Sync a sharded cache between platforms

Building the sharded cache (`o3b dataset init`) is expensive, so move the result
rather than rebuilding it on the next cluster:

```bash
o3b dataset sync-shard -d hc3d_frame_object_train_cat_sharded -s slurm -t slurm_jupiter
o3b dataset sync-shard -d hc3d_frame_object_train_cat_sharded -s slurm -t slurm_jupiter -c backpack
o3b dataset sync-shard -d hc3d_frame_object_train_cat_sharded -s slurm -t slurm_jupiter -c '*' -n
```

Both platforms resolve the same dataset config, so only the
`path_datasets_preprocess` prefix differs and `sharded/<sharded_name>` pairs the
two sides. `-c` selects the directory through `${category}`; `-c '*'` takes every
per-category directory at once, and `-n` previews without copying.

**This runs on your machine, and has to.** Neither cluster can ssh to the other —
the LMB nodes only reach the outside through their HTTP proxy, `kislogin1` does
not even resolve from Jülich, and JSC wants a TOTP token per connection that only
your local `ControlMaster` can answer. So the shards are streamed *through* here
in one pass, without staging anything on local disk:

```
ssh SRC 'cd <dir> && tar -cf - --files-from=-' | ssh TGT 'cd <stage> && tar -xf -'
```

That measures ~140 MB/s slurm → jupiter (~65 s for a 8.9 GB single-category
directory). `--compress` exists but is rarely worth it: the shard payload is
already compressed, and the compressed relay measured *slower* than the plain one.
When one side is local (`ssh: False`) it uses `rsync` instead, which also resumes
partial files.

Files land in `<target>.insync` and are moved into place with a single `mv`, so an
interrupted transfer never leaves a half-populated directory that HuggingFace
would load as if it were complete. Re-runs compare relative path and size and send
only what is missing, so they resume rather than restart; an identical target is
skipped, and one that exists but differs is left alone unless `--override`.

### Publish a sharded cache on the HuggingFace Hub

Instead of moving shards from cluster to cluster, push them once to the repo the
dataset config names in `huggingface_name`. Every hc3d cache goes into the one
repo [`GenIntelLab/HouseCorr3D`](https://huggingface.co/datasets/GenIntelLab/HouseCorr3D)
and is told apart by `huggingface_config_name` — what the Hub UI calls a
*subset*. That name mirrors `${sharded_name}`, which interpolates `${category}`,
so there is one subset per split-variant and category and a consumer pulls only
the subset it needs:

```bash
o3b dataset hf-upload -d hc3d_frame_object_test_pair_cat_sharded --override -p slurm_lmbl40 --remote -a "-c backpack"
o3b dataset hf-upload -d hc3d_frame_object_train_cat_sharded -p slurm_lmbl40 --remote -a "-c backpack,-c book"
o3b dataset hf-upload -d hc3d_frame_object_test_real_pair_cat_sharded -p slurm_lmbl40 -c bread -n
```

`--remote` submits the upload as an sbatch job on the platform holding the shards
(`-a` one job, and one subset, per category), `-n` previews path/size/target URL,
and `--override` replaces a subset already in the repo — dropping shards the
rebuilt cache no longer has. Without it, a subset that is already there is left
alone, so a re-run picks up where an interrupted one stopped. Because the subsets
share a single repo, every per-category job commits to that same repo: the Hub
allows 128 repository commits per hour and each category costs ~2, so a
50-category sweep is about the ceiling — split larger ones into waves. A new repo
is created private; `--public` makes it public. The token comes from
`credentials.huggingface.token` in the platform config and is exported into
remote jobs as `HF_TOKEN`. Every upload prints the account and token role it is
acting as, because that credential overrides any `huggingface-cli login` on the
machine.

**The cache is converted to Parquet on the way up.** The local cache is
`save_to_disk` output (`.arrow` + `state.json`), which the Hub cannot serve: a
repo holding it has no dataset viewer and no Croissant metadata. `hf-upload`
therefore pushes through `Dataset.push_to_hub`, which writes Parquet shards and
maintains the README `configs:` block both features are built from. Each cache
becomes one config named after its `sharded_name` — which carries the shard
parameters too (item cap, shard size, resolution, mesh type), so caches differing
only in those sit side by side in the repo instead of overwriting one another —
and a cache with a mesh modality gets its deduplicated sidecar as a second,
`<name>_meshes` config beside it. The round-trip is lossless (same Arrow schema,
same nested tensor records); the viewer shows rows, columns and schema, but the
tensor blobs render as truncated binary rather than image previews, since the
codec stores zstd-compressed bytes rather than `datasets` `Image` features.

Setting `use_huggingface: true` in the dataset config flips the *loading* side:
`o3b dataset init` / `viz` / a benchmark run then `load_dataset`s
`<huggingface_name>` subset `<huggingface_config_name>` (into the `datasets` cache, i.e.
`HF_DATASETS_CACHE` / the platform's `path_hf_datasets_cache`) instead of building
the cache from raw data. Nothing else changes downstream — items decode exactly as
they do from a local build — a machine that already has
`sharded/<sharded_name>` on disk keeps using it and never contacts the hub, and no
index or ROPE/SOPE files are needed on a machine that only consumes the hub copy.

## Benchmark

### Run locally

```bash
o3b bench run -b hc3d_crsp3d_object_pair_nn -a category/housecorr3d_5
```

### Run on Slurm

```bash
o3b bench rrun -p slurm_lmbl40 -b hc3d_crsp3d_object_pair_nn -a category/housecorr3d_5
```

`rrun` uploads the benchmark and ablation YAMLs from your working tree, but the
Python it runs comes from the checkout on the cluster. Where the compute nodes
have no route to GitHub (JUPITER), that checkout only ever advances during
`o3b platform setup` — so a job can silently run whatever was last pulled.
`--pull` refreshes it first and submits nothing if the pull fails:

```bash
o3b bench rrun -p slurm_jupiter_morpheus -b hc3d_crsp3d_frame_object_pair_nn \
  -a method/frame_object/morpheus.yaml,morpheus/backbone/dinov2_vitl.yaml --pull
```

The same flag works on the interactive shell:

```bash
o3b platform runi -p slurm_jupiter_morpheus --pull
```

### HouseCorr3D benchmark: the Morpheus sweeps

One job per category (`category/housecorr3d` = all 50, `category/housecorr3d_5` =
the 5 the real/ROPE data annotates). Adding `morpheus/dataset/use_hf` to the combo sets
`use_huggingface: true` on both the eval and the training dataset, so a platform
without the sharded caches on disk pulls them from
[`GenIntelLab/HouseCorr3D`](https://huggingface.co/datasets/GenIntelLab/HouseCorr3D)
instead of needing the index and the raw ROPE/SOPE data. Where the caches are
already there it changes nothing — the local directory always wins.

Train from scratch, then evaluate (no `ckpts/`, so each job runs its own training
pass and writes `morpheus.ckpt` into its run directory):

```bash
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/morpheus.yaml,category/housecorr3d
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/morpheus.yaml,morpheus/dataset/use_hf,category/housecorr3d
```

Evaluate the trained checkpoints — `ckpts/morpheus/morpheus_hf.yaml` maps each
category to an `hf://` URL in the model repo, downloaded on demand and cached, so
no run directories are needed; training is then skipped, since a checkpoint at
`train.epochs` counts as complete. Swap in `ckpts/morpheus/morpheus.yaml` to read
the same checkpoints out of `${platform.path_exps}/<run_name>/` instead:

```bash
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus_hf.yaml,category/housecorr3d
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus_hf.yaml,morpheus/dataset/use_hf,category/housecorr3d
```

Same checkpoints against the real (ROPE) test pairs: `morpheus/dataset/hc3d_real`
swaps only the eval dataset for `hc3d_frame_object_test_real_pair_cat_sharded`,
so training stays synthetic and the sweep narrows to the 5 annotated categories:

```bash
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus_hf.yaml,morpheus/dataset/hc3d_real/hc3d_real.yaml,category/housecorr3d_5
o3b bench rrun -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus_hf.yaml,morpheus/dataset/hc3d_real/hc3d_real.yaml,morpheus/dataset/use_hf,category/housecorr3d_5
```

`bench fetch` / `bench viz` take the same `-b` / `-a` pair to collect the runs'
metrics into `tables/` and to browse their qualitative renders.

### Publish the trained checkpoints

`ckpts/morpheus/morpheus_hf.yaml` above only works once the checkpoints are on
the Hub. `bench hf-upload` puts them there — it takes the same `-b` / `-a` line
as a run, and uploads whatever checkpoint *that* run would load, read out of the
resolved `method.checkpoints_cats`. So it is pointed at the run-directory
ablation, `ckpts/morpheus/morpheus.yaml`, not at the `_hf` one:

```bash
o3b bench hf-upload --remote -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus.yaml,category/housecorr3d -n
o3b bench hf-upload --remote -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus.yaml,category/housecorr3d
```

`--remote` submits the upload as an sbatch job on `-p`, so the checkpoints go
straight from that platform to the Hub — the same idea as `o3b dataset hf-upload
--remote`. Without it the upload runs here, which means every file is first
pulled off the cluster and then pushed to the Hub: 4.6 GB each way for the
50-category sweep, instead of one hop. The local benchmark/ablation YAMLs are
staged on the platform as `bench rrun` does, so an uncommitted edit to the
`ckpts/` ablation still applies.

Each category lands at `<prefix>/<category>/<basename>` — for the config above,
`morpheus/<category>/morpheus.ckpt` in the *model* repo `GenIntelLab/HouseCorr3D`
(a different Hub namespace from the identically named *dataset* repo holding the
sharded caches, so the two never collide). The path carries no run name or
timestamp, which is what lets `morpheus_hf.yaml` hardcode it and a retrained
category replace its file in place. `-n` previews, `--override` replaces a
checkpoint already in the repo instead of skipping it, `--repo` / `--prefix`
override the `checkpoints_huggingface` block, and `--private` creates a new repo
private — the default is public, since a `_hf` ablation is only usable without a
token if the checkpoints it names are.

Without `--remote` the upload needs the files on this machine, so a remote `-p`
is fetched first through the same code path as `bench rsync`, which copies them
without publishing:

```bash
o3b bench rsync -p slurm_lmbl40_morpheus -b hc3d_crsp3d_frame_object_pair_nn -a method/frame_object/morpheus.yaml,ckpts/morpheus/morpheus.yaml,category/housecorr3d
```

That lands them in `${platform.path_exps}` as the `-t` platform resolves it
(default `default`, i.e. here) — which is where a local `bench run` with the same
ablation then looks. Already-copied checkpoints are skipped, so running the two
commands in sequence transfers nothing twice.

### Sync offline W&B runs

Platforms whose compute nodes cannot reach the W&B servers set
`wandb_mode: offline`, so runs pile up in `<repo>/wandb/` and never appear in the
UI. `wbsync` uploads them from the login node, which does have connectivity:

```bash
o3b bench wbsync -p slurm_jupiter -n          # list what is pending, upload nothing
o3b bench wbsync -p slurm_jupiter             # upload, then reclaim disk
o3b bench wbsync -p slurm_jupiter --no-clean  # upload, keep everything on disk
```

After uploading it cleans up by default, so the offline runs do not grow without
bound. A run is deleted only once it is over: uploaded, and produced by a SLURM
job that is no longer queued. Each offline run records its job id, so this is
checked against `squeue` rather than guessed from age — **a run whose job is
still queued is never deleted**. Neither is one that has not been uploaded, nor
one whose state cannot be established (no job id, or `squeue` unavailable), and
nothing on the server is ever affected. `-n` deletes nothing at all and prints
the classification:

```
  2 running, 3 pending, 46 done
    KEEP     offline-run-20260810_092431-4gr123d5   slurm job 1299711 still queued
    KEEP     offline-run-20260810_092702-zy5932ns   not uploaded yet
    would rm offline-run-20260807_171912-gq51znil   slurm job 1279152 finished
```

`--no-clean` keeps everything. `--clean-old-hours N` adds a second guard, sparing
anything that started less than N hours ago.

This needs credentials on the login node: either set `credentials.wandb.api_key`
and run `o3b platform setup --creds-only`, or `wandb login` there once.
