# Datasets

Every dataset goes through the same four commands:

```bash
o3b dataset fetch -d <config>    # get the raw data onto disk
o3b dataset index -d <config>    # build the SQLite index over it
o3b dataset init  -d <config>    # materialise the sharded Arrow cache (sharded configs only)
o3b dataset viz   -d <config>    # browse it
```

A *config* is a short name resolved from
`third_party/o3b/src/configs/dataset/<name>.yaml`, or a path to a YAML file.
`-p <platform>` overrides the config's `path_datasets_raw` /
`path_datasets_preprocess` with that platform's (see
[platform.md](platform.md)); `-c <categories>` overrides `categories` and sets
`${category}`, which most sharded names interpolate.

**You do not need any of the first three steps to work with HouseCorr3D.** The
sharded caches are published on the Hub, so a fresh machine can go straight to
the last one:

```bash
o3b dataset viz -d hc3d_frame_object_test_pair_cat_sharded --use-huggingface -c backpack
```

The rest of this file is about producing those caches.

---

## HouseCorr3D

| | |
|---|---|
| **Class** | `HouseCorr3D` (objects and object pairs), `HouseCorr3DFrame` (frame objects) |
| **Raw data** | Omni6DPose: `PAM/` (object meshes), `Meta/`, `ROPE/` (real, test only), `SOPE/` (synthetic, train + test) |
| **Default paths** | `{path_datasets_raw}/Omni6DPose/`, `{path_datasets_preprocess}/Omni6DPose_Preprocess/` |
| **Index** | `index.db` (objects) and `frames.db` (one row per object instance visible in one frame) |

### Configs

| Config | Item type | Split | `filter_is_real` |
|--------|-----------|-------|------------------|
| `hc3d_object` | `object` | test | `false` |
| `hc3d_object_pair` | `object_pair` | test | `false` |
| `hc3d_frame_object_test` | `frame_object` | test | `false` (SOPE) |
| `hc3d_frame_object_test_real` | `frame_object` | test | `true` (ROPE, 5 categories) |
| `hc3d_frame_object_train` | `frame_object` | train | `false` |
| `hc3d_frame_object_test_pair` | `frame_object_pair` | test | `false` |
| `hc3d_frame_object_test_real_pair` | `frame_object_pair` | test | `true` (5 categories) |
| `*_cat_sharded` | as above | | + single-category Arrow cache |

The real (ROPE) data is keypoint-annotated for `bread`, `facial_cream`,
`hair_dryer`, `handbag`, `tooth_brush` only. Pair configs need no index of their
own — pairs are derived at load time from the base index.

### 1 · Fetch

```bash
o3b dataset fetch -d hc3d_object
```

Without `--url` this only prints the expected on-disk layout and exits — the
Omni6DPose data is not downloadable from a stable public URL, so place it under
`{path_datasets_raw}/Omni6DPose/` yourself (`PAM/object_meshes/<object_id>/mesh.obj`,
`Meta/<object_id>.json`, `ROPE/`, `SOPE/`). With `--url <zip>` it downloads and
extracts for you.

### 2 · Index

```bash
o3b dataset index -d hc3d_object                              # → index.db (objects)
o3b dataset index -d hc3d_frame_object_test                   # → frames.db (synthetic test)
o3b dataset index -d hc3d_frame_object_test_real              # → frames.db (real test)
o3b dataset index -d hc3d_frame_object_train                  # → frames.db (train)
o3b dataset index -d hc3d_frame_object_train -p slurm_lmbl40 --remote   # as an sbatch job
```

Build `index.db` first: the frame datasets read the objects table from it for
mesh, keypoint and symmetry lookup, whatever the item type.

`--remove` deletes the existing index before rebuilding. `--max N` stops after N
rows (for a quick smoke test) — note this is *not* the same as the config's
`filter_count_max`, which applies at query time.

> `filter_count_max` is baked into `frames.db` at index time. A stale index
> built with a lower cap silently changes pair sampling and therefore benchmark
> numbers — if a config's cap changed, re-index with `--remove`.

Converted meshes (`mesh_type: mc16`, …) need no build step: they are generated
on first access and cached under `{path_preprocess}/mesh/<mesh_type>/<object_id>.glb`
under a per-mesh lock, so parallel workers convert each one once.

### 3 · Init — build the sharded caches

A `*_cat_sharded` config materialises its items once into
`{path_preprocess}/sharded/<sharded_name>` (HuggingFace `save_to_disk`) and
loads them from there afterwards. `sharded_name` interpolates `${category}` plus
the shard parameters, so caches that differ in item cap / shard size /
resolution / mesh type sit side by side instead of overwriting one another:

```
hc3d_frame_object_test_n1000_b100_r512_mmc16_cbackpack
hc3d_frame_object_train_n50000_b100_r512_mmc16_cbackpack
```

Anything applied by `sharded_transform` (here the 512×512 `CropCamBBox2D`) is
baked in at build time, so reads pay no crop cost — and changing it requires a
rebuild.

`-a` starts one run per comma-separated fragment of extra arguments; with
`--remote` each becomes its own sbatch job, which is how a 50-category cache is
built in parallel.

**Synthetic test pairs** (the benchmark's eval set):

```bash
o3b dataset index -d hc3d_frame_object_test -p slurm_lmbl40 --remote
o3b dataset init  -d hc3d_frame_object_test_pair_cat_sharded --override -p slurm_lmbl40 --remote \
  -a "-c backpack,-c book,-c bottle,-c box,-c bread,-c coconut,-c conch,-c corn,-c dinosaur,-c dish,-c doll,-c egg,-c eraser,-c facial_cream,-c flower_pot,-c glasses_case,-c hair_dryer,-c hamburger,-c handbag,-c hand_cream,-c knife,-c lemon,-c light,-c lotus_root,-c mango,-c mangosteen,-c medicine_bottle,-c mouse,-c mug,-c orange,-c pillow,-c pomegranate,-c power_strip,-c remote_control,-c sausage,-c shampoo,-c shoe,-c shrimp,-c teapot,-c tooth_brush,-c tooth_paste,-c toy_animals,-c toy_boat,-c toy_bus,-c toy_car,-c toy_motorcycle,-c toy_plane,-c toy_train,-c toy_truck,-c wallet"
o3b dataset viz   -d hc3d_frame_object_test_pair_cat_sharded -p slurm_lmbl40 --remote -c backpack
```

**Real (ROPE) test pairs** — same shape, 5 annotated categories, its own
`sharded_name` so the two never collide:

```bash
o3b dataset index -d hc3d_frame_object_test_real -p slurm_lmbl40 --remote
o3b dataset init  -d hc3d_frame_object_test_real_pair_cat_sharded --override -p slurm_lmbl40 --remote \
  -a "-c bread,-c facial_cream,-c hair_dryer,-c handbag,-c tooth_brush"
o3b dataset viz   -d hc3d_frame_object_test_real_pair_cat_sharded -p slurm_lmbl40 --remote -c bread
```

**Train** (single frame objects, not pairs — this is what the methods train on):

```bash
o3b dataset index -d hc3d_frame_object_train -p slurm_lmbl40 --remote
o3b dataset init  -d hc3d_frame_object_train_cat_sharded -p slurm_lmbl40 --remote \
  -a "-c backpack,-c book,-c bottle,-c box,-c bread,-c coconut,-c conch,-c corn,-c dinosaur,-c dish,-c doll,-c egg,-c eraser,-c facial_cream,-c flower_pot,-c glasses_case,-c hair_dryer,-c hamburger,-c handbag,-c hand_cream,-c knife,-c lemon,-c light,-c lotus_root,-c mango,-c mangosteen,-c medicine_bottle,-c mouse,-c mug,-c orange,-c pillow,-c pomegranate,-c power_strip,-c remote_control,-c sausage,-c shampoo,-c shoe,-c shrimp,-c teapot,-c tooth_brush,-c tooth_paste,-c toy_animals,-c toy_boat,-c toy_bus,-c toy_car,-c toy_motorcycle,-c toy_plane,-c toy_train,-c toy_truck,-c wallet"
o3b dataset viz   -d hc3d_frame_object_train_cat_sharded -p slurm_lmbl40 --remote -c backpack
```

`--override` forces `sharded_override=True`, i.e. rebuild even if the cache is
already there. Without it an existing directory is loaded as-is — which is what
you want on a re-run, and a trap when a config changed.

> **A modality that was `None` at build time stays `None` forever.** The shards
> store exactly what the loader produced, so a missing decoder (e.g. an OpenCV
> build that cannot read the EXR depth maps) silently poisons the cache instead
> of failing. Check a freshly built shard in `viz` before launching a sweep, and
> remember that a *child* config's modality list replaces the parent's rather
> than extending it.

### 4 · Publish / move the caches

Once built, a cache can be pushed to the Hub — one repo,
[`GenIntelLab/HouseCorr3D`](https://huggingface.co/datasets/GenIntelLab/HouseCorr3D),
with one *subset* per `sharded_name` (so one per split-variant and category),
plus a `<name>_meshes` sidecar subset wherever a mesh modality is stored
deduplicated:

```bash
o3b dataset hf-upload -d hc3d_frame_object_test_pair_cat_sharded --override -p slurm_lmbl40 --remote -a "-c backpack"
o3b dataset hf-upload -d hc3d_frame_object_train_cat_sharded -p slurm_lmbl40 --remote -a "-c backpack,-c book"
o3b dataset hf-upload -d hc3d_frame_object_test_real_pair_cat_sharded -p slurm_lmbl40 -c bread -n
```

`--remote` submits the upload as a job on the platform holding the shards (one
job, and one subset, per `-a` entry), `-n` previews path / size / target URL,
`--override` replaces a subset already in the repo (dropping shards the rebuilt
cache no longer has) — without it an existing subset is skipped, so a re-run
resumes an interrupted upload. A new repo is created private; `--public` makes
it public.

The `save_to_disk` cache (`.arrow` + `state.json`) is converted to **Parquet** on
the way up via `Dataset.push_to_hub`: the Hub serves no dataset viewer and no
Croissant metadata for raw Arrow. The round-trip is lossless (same schema, same
nested tensor records); the viewer shows rows and schema, but tensor blobs
render as truncated binary, since the codec stores zstd-compressed bytes rather
than `datasets` `Image` features.

Because all subsets share one repo, every per-category job commits to it: the
Hub allows 128 repository commits per hour and each category costs ~2, so a
50-category sweep is about the ceiling — split larger ones into waves. Check the
`as <user> (token: <role>)` line a dry run prints before a bulk upload; the
token must be a GenIntelLab member *with write role*.

To move a cache between clusters without going through the Hub:

```bash
o3b dataset sync-shard -d hc3d_frame_object_train_cat_sharded -s slurm -t slurm_jupiter -c '*'
o3b dataset sync-shard -d hc3d_frame_object_train_cat_sharded -s slurm -t slurm_jupiter -c backpack
o3b dataset sync-shard -d hc3d_frame_object_train_cat_sharded -s slurm -t slurm_jupiter -c '*' -n
```

Both platforms resolve the same config, so only the `path_datasets_preprocess`
prefix differs and `sharded/<sharded_name>` pairs the two sides. `-c` selects the
directory through `${category}`, `-c '*'` takes every per-category directory,
`-n` previews.

**This runs on your machine, and has to.** Neither cluster can ssh to the other —
the LMB nodes only reach the outside through their HTTP proxy, `kislogin1` does
not resolve from Jülich, and JSC wants a TOTP token per connection that only your
local `ControlMaster` can answer. The shards are therefore streamed *through*
here in one pass, without staging anything on local disk:

```
ssh SRC 'cd <dir> && tar -cf - --files-from=-' | ssh TGT 'cd <stage> && tar -xf -'
```

That measures ~140 MB/s slurm → jupiter (~65 s for an 8.9 GB single-category
directory). `--compress` exists but is rarely worth it: the payload is already
compressed and the compressed relay measured *slower*. When one side is local it
uses `rsync` instead, which also resumes partial files. Files land in
`<target>.insync` and are moved into place with one `mv`, so an interrupted
transfer never leaves a half-populated directory that HuggingFace would load as
complete. Re-runs compare relative path and size and send only what is missing.

### 5 · Consume from the Hub

`use_huggingface: true` in the config (or `--use-huggingface` on `viz`) flips the
*loading* side: `init` / `viz` / a benchmark run then `load_dataset`s the subset
into `HF_HOME` instead of building the cache from raw data.

```bash
o3b dataset viz -d hc3d_frame_object_test_pair_cat_sharded --use-huggingface -c backpack
o3b dataset viz -d hc3d_frame_object_test_real_pair_cat_sharded --use-huggingface -c backpack
o3b dataset viz -d hc3d_frame_object_train_cat_sharded --use-huggingface -c backpack
o3b dataset viz -d hc3d_frame_object_train_cat_sharded --no-use-huggingface -c backpack   # force local build
```

It is a **fallback, not a switch**: `_setup_sharded` looks at
`{path_preprocess}/sharded/<sharded_name>` first and only reaches for the Hub
when that directory is missing. So on a platform that already holds the caches
it changes nothing, and on a fresh machine — no `index.db`, no `frames.db`, no
ROPE/SOPE — the same command works anyway. Items decode exactly as they do from
a local build. Downloads are ~2 GB per test category, so point `path_hf_home` at
persistent storage rather than node-local `/tmp` for a big sweep.

Only sharded configs have a Hub copy; on a config without `sharded_name` the
flag warns and is ignored. The equivalent for a benchmark run is the
`morpheus/dataset/use_hf` ablation — see [bench.md](bench.md).

### Visualising

```bash
o3b dataset viz -d hc3d_object                       # viser 3-D browser
o3b dataset viz -d hc3d_object --render              # pyrender viewpoint strip (matplotlib)
o3b dataset viz -d hc3d_object --render --renderer nvdiffrast --render-frames 6
o3b dataset viz -d hc3d_frame_object_test            # 2-D overlay browser
o3b dataset viz -d hc3d_frame_object_test_pair --object-centric
o3b dataset viz -d hc3d_object --port 8090           # pin the viser port
```

`--remote` runs the viewer in an interactive job on the platform's compute node
and tunnels its viser port to `http://localhost:8080` (`--port` to change),
which is how you look at data that only exists on a cluster:

```bash
o3b dataset viz -d hc3d_frame_object_train_1k_cat_sharded -p slurm_lmbl40 --remote
```

Other useful flags: `--limit N`, `--object-id ID`, `--filter-has-kpts`,
`--frame-stride N`, `--frames-per-scene N`, `--debug` (draws front/top/right
frustums).

### Axis conventions

```bash
o3b dataset tform -d hc3d_object
```

Interactive viewer for determining a dataset's `obj_gl_tform4x4_obj_raw`. The
mesh side of the project is OpenGL (+Y up, −Z forward); the ROPE/SOPE frame data
is CV (+Z forward) and is converted by `cam_tform4x4_cam_raw` in `hc3d.yaml`.

---

## DenseMatcher

| | |
|---|---|
| **Configs** | `dm`, `dm_object`, `dm_object_pair` |
| **Class** | `DenseMatcher` |
| **Item types** | `object`, `object_pair` |
| **Content** | diverse 3-D meshes organised by category for dense correspondence |
| **Paths** | `{path_datasets_raw}/DenseMatcher/`, `{path_datasets_preprocess}/DenseMatcher_Preprocess/` |

```bash
o3b dataset fetch -d dm_object
o3b dataset index -d dm_object
o3b dataset viz   -d dm_object --limit 20
```

Its benchmark is `dm_crsp3d_object_pair_nn` with `category/densematcher`.

> Textured `mc*` meshes carry xatlas seam-duplicated vertices and are therefore
> not watertight — weld them before any spectral / functional-map method
> (`method/object/mesh_type_dmweld`).

---

## OpenTT

| | |
|---|---|
| **Config** | `opentt` |
| **Class** | `OpenTT` |
| **Item type** | `Scene` (sliding-window video clip) |
| **Content** | table tennis matches with per-frame game-event annotations |
| **Videos** | 12 full-HD recordings at **120 fps** from a static side-view camera |
| **Splits** | `train` (5 games) · `test` (7 games) · `all` |
| **License** | CC BY-NC-SA 4.0 |
| **Paper** | [arXiv 2512.19327](https://arxiv.org/abs/2512.19327) |

| Asset | Origin |
|---|---|
| Annotation JSONs | [github.com/moamal01/table_tennis_data](https://github.com/moamal01/table_tennis_data) |
| MP4 videos | `https://lab.osai.ai/datasets/openttgames/data/` |

```
{path_datasets_raw}/OpenTT/
    annotations/{train,test}/*.json
    videos/{train,test}/*.mp4
{path_datasets_preprocess}/OpenTT_Preprocess/
    manifest.json          # frame counts per video (written by index)
```

```bash
o3b dataset fetch -d opentt                       # annotations (KB) + videos (several GB)
o3b dataset index -d opentt                       # scan videos, write manifest.json
o3b dataset viz   -d opentt --limit 4             # 4 clip strips in matplotlib
o3b dataset viz   -d opentt --limit 4 --object-id game_1
o3b dataset viz   -d opentt --frames-per-scene 4
```

### Annotations

Each JSON maps an integer frame number to an event label. Frames without an
annotation get `event = None`.

**Ball events** — `bounce` (on the table), `net`, `empty_event` (explicitly no
event).

**Point endings** — prefixed with the side that caused them: `left_`/`right_` +
`net` (hits net or own-side table), `winner` (unreachable shot), `double_bounce`,
`out`, `miss_on_own_side`, `not_hitting_ball`.

**Stroke events** — a space-separated triple `<technique> <lean> <feet>`:

```
left_forehand_loop  right_leaning  both_feet_planted
```

*Technique*: `left_`/`right_` + `forehand_`/`backhand_` + one of `serve`, `loop`,
`block`, `push`, `flick`, `lob`, `smash`.
*Lean*: `neutral` · `back_heavy` · `front_heavy` · `right_leaning` · `left_leaning` · `unknown`.
*Feet*: `both_feet_planted` · `both_feet_lifted` · `right_foot_lifted` · `left_foot_lifted` · `unknown`.

### Config knobs

| Key | Default | Meaning |
|---|---|---|
| `split` | `train` | `train`, `test`, or `all` |
| `scene_length` | `16` | frames T per returned clip |
| `extra.frame_stride` | `1` | step between frame indices within a clip |
| `extra.clip_stride` | `scene_length × frame_stride` | step between clip start frames |
| `filter_count_max` | `null` | cap on the number of clips |

At 120 fps with `frame_stride: 4` a clip spans `16 × 4 / 120 ≈ 0.5 s`.

### Returned type

```python
@dataclass
class Scene:
    scene_id:    str              # e.g. "game_1_0002048"
    rgbs:        Tensor           # (T, H, W, 3)  float32 in [0, 1]
    events:      list[str|None]   # T entries
    scoreboards: list[dict|None]  # T entries — {"bbox": [x1,y1,x2,y2],
                                  #   "score_left": int, "score_right": int}
```

`scoreboards` is populated when `{path_preprocess}/scoreboards.db` exists (see
below); each entry holds the nearest stored result within 45 frames.
`collate_scenes()` batches several:

```python
from o3b.data.datatypes import collate_scenes
batch = collate_scenes([scene_a, scene_b])
# batch.rgbs       (B, T_max, H, W, 3)
# batch.rgbs_mask  (B, T_max)  bool — True for valid (non-padded) frames
# batch.events / batch.scoreboards   list[list[...]]  (B, T_max)
```

### Preprocess — scoreboard detection

Two phases: draw the scoreboard / left-score / right-score boxes once per video,
then run a VLM over the sampled frames to read the scores into
`scoreboards.db`. Both are resumable — already-handled items are skipped unless
`--override`.

```bash
o3b dataset preprocess -d opentt --annotate                     # phase 1, interactive
o3b dataset preprocess -d opentt --device cuda:0                # phase 2
o3b dataset preprocess -d opentt --video game_1 --debug
o3b dataset preprocess -d opentt --model <any Qwen-VL id>       # default: Qwen/Qwen3-VL-2B-Instruct
o3b dataset preprocess -d opentt --db /tmp/scores.db
o3b dataset preprocess -d opentt --remove                       # drop all rows and exit
```

| Flag | Default | Meaning |
|---|---|---|
| `--annotate` | off | interactive bbox annotation (`video_bboxes.json`) instead of VLM |
| `--model` | `Qwen/Qwen3-VL-2B-Instruct` | HuggingFace VLM id |
| `--device` | `cpu` | torch device for inference |
| `--video` | *(all)* | restrict to one video name |
| `--db` | `{path_preprocess}/scoreboards.db` | SQLite output path |

`scoreboards` table: `video_name`, `frame_idx`, `bbox_x1/y1/x2/y2` (NULL if not
detected), `score_left`, `score_right`, `score_raw` (the raw model output, for
re-parsing).

### Python API

```python
from pathlib import Path
from o3b.dataset.dataset import DatasetConfig, build_dataset
from o3b.dataset.opentt import OpenTT

cfg = DatasetConfig(
    class_name   = "OpenTT",
    path_raw     = Path("data/OpenTT"),
    split        = "train",
    scene_length = 16,
    extra        = {"frame_stride": 4, "clip_stride": 64},
)

OpenTT.fetch(cfg)
OpenTT.index(cfg)

ds    = build_dataset(cfg)
scene = ds[0]
scene.viz()

loader = ds.build_loader(batch_size=4, collate_fn=ds.collate_fn)
```

---

## Other utilities

```bash
o3b dataset sshfs -d uco3d -p slurm          # mount a remote platform's dataset dirs
o3b dataset sshfs -d uco3d -p slurm -u       # unmount
```

Mounts into `path_datasets_sshfs`, deliberately not `path_datasets_raw`, so a
mount can never land on top of a partial local copy of the same dataset.
