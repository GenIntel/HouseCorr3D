# Setup

Everything here installs the same two packages:

| Package | Location | Role |
|---------|----------|------|
| `o3b` | `third_party/o3b/src/o3b/` | the `o3b` CLI, datasets, benchmark/platform plumbing |
| `housecorr3dv2` | `src/housecorr3dv2/` | the HouseCorr3D methods and benchmark/ablation configs |

`housecorr3dv2` declares no console script — it is reached entirely through the
`o3b` CLI, which discovers its methods through the `o3b.methods` entry points in
the superproject's `pyproject.toml`. Both packages therefore have to be
installed (editable) into the same environment, which is what the setup scripts
below do.

---

## Local install from scratch

```bash
git clone --recurse-submodules git@github.com:GenIntel/housecorr3d.git
cd housecorr3d
bash third_party/o3b/setup/setup_local.sh --deps morpheus
source venv/bin/activate
o3b dataset viz -d hc3d_frame_object_test_pair_cat_sharded --use-huggingface -c backpack
```

If the clone was made without `--recurse-submodules`:

```bash
git submodule update --init --recursive
```

`setup_local.sh` creates `venv/` next to the repo, installs torch and the
CUDA-built extensions, then `pip install -e third_party/o3b && pip install -e .`.
It is the local mirror of what `o3b platform setup` runs on a cluster — the same
`setup/setup_slurm.sh` underneath, with the parameters a platform config would
otherwise supply resolved from your machine instead. It never touches your
working tree (no clone, no pull, no submodule update) unless you ask for it.

| Flag | Default | Meaning |
|------|---------|---------|
| `--deps a,b` | *(none)* | optional dependency groups: `trinity`, `diff3f`, `densematcher`, `genpose2`, `morpheus`, `geco`, `mrf3dtopo`, `magicpony`, `partfield` |
| `--python X.Y` | first of 3.12 / 3.11 / 3.13 / 3.10 that can build a venv | an existing `venv/` keeps its own interpreter |
| `--torch X.Y.Z` | `2.6.0` | torch version (picks the matching `cuXXX` wheel index) |
| `--cuda DIR` | autodetected under `/usr/local` | CUDA toolkit used to *build* the extensions (the torch wheels bring their own runtime) |
| `--venv DIR` | `<repo>/venv` | environment to create/reuse |
| `--conda` / `--path-conda DIR` | off / `$HOME/miniconda3` | install into a conda env instead, with the CUDA toolchain from conda |
| `--pull` / `--submodules` | off | `git pull` / `git submodule update --init --recursive` first |

Every flag also has an environment-variable form (`DEPS`, `PYTHON_VERSION`,
`TORCH_VERSION`, `PATH_CUDA`, `VENV_PATH`, `USE_CONDA`, …).

Pick the deps groups for the methods you intend to run — `--deps morpheus` for
`MorpheusMethod` (the HouseCorr3D method), nothing at all if you only want the
dataset browser and the benchmark CLI. Groups are additive and can be added
later by re-running the script with a longer list.

Optional renderer back-ends, neither installed by default:

```bash
pip install pyrender2                                      # software renderer
pip install git+https://github.com/NVlabs/nvdiffrast.git   # GPU renderer
```

### Manual install

If you already have a working environment and only want the two packages in it:

```bash
pip install -e third_party/o3b
pip install -e .
```

This skips torch, the CUDA extensions and every deps group, so it is enough for
the dataset and benchmark CLI but not for the methods that need compiled
extensions.

**Re-install after adding a method.** `o3b.methods` entry-point metadata is
baked in at install time, so a new `@register_method("XMethod")` class is
invisible until `pip install -e .` runs again — `build_method` then raises
"Unknown method" and lists what it can see. `o3b platform setup` re-installs on
every run, so clusters pick it up there.

---

## Cluster install from scratch

```bash
o3b platform setup -p slurm_lmbl40_morpheus
```

This needs the local install first (it *is* the `o3b` CLI), plus the two
prerequisites below. It then, on the platform named by
`third_party/o3b/src/configs/platform/slurm_lmbl40_morpheus.yaml`:

1. clones (or pulls) the superproject from the HTTPS URL of your local `origin`
   remote into `${path_ws}/<repo name>`, with submodules, authenticating through
   a credential helper backed by `credentials.github.token`;
2. stages your gitignored `credentials/custom/*.yaml` into that checkout and
   writes `credentials.wandb.api_key` into the remote `~/.netrc` (which is what
   the `wandb` CLI actually reads — the YAML is only ever read by `o3b`);
3. builds the environment — `use_conda: true` on the LMB cluster, so
   `${path_conda}/envs/<repo>_py310_cu124_torch26_morpheus` — and installs the
   platform's `deps:` groups (`morpheus` for this platform);
4. `pip install -e third_party/o3b && pip install -e .`.

Steps 1–4 run as an sbatch job on a compute node, except on platforms with
`setup_on_login: true` (JUPITER), where the compute nodes have no route to
GitHub and the whole setup runs on the login node instead.

**It pulls from GitHub, not from your working tree** — local commits have to be
pushed first, or the cluster runs whatever was last pushed. Two shortcuts skip
the (slow) dependency install:

```bash
o3b platform setup -p slurm_lmbl40_morpheus --pull-only    # only refresh the checkout
o3b platform setup -p slurm_lmbl40_morpheus --creds-only   # only re-install credentials
```

`--pull-only` is cheap enough to run before every submission; `o3b bench rrun
--pull` and `o3b platform runi --pull` call exactly this. `--creds-only`
re-ships the credentials without touching the checkout.

### Prerequisite 1 — an ssh host

Every non-local platform config names an `ssh:` host that must resolve through
your `~/.ssh/config` (`slurm` → `kis3bat1.rz.ki.privat` for the LMB cluster).
`third_party/o3b/src/configs/platform/ssh-config-template` is a working example
to copy entries from. Use `ControlMaster` for hosts asking for a token per
connection.

### Prerequisite 2 — your own paths

The shipped platform configs carry one developer's username and workspace
(`username: sommerl`, `path_ws: /work/dlclarge1/sommerl-od3d`). Override them in
a gitignored custom file rather than editing the tracked configs — each config
in the chain ends with an `optional custom@:` entry for exactly that:

| Platform | Custom file (gitignored) | Template next to it |
|----------|--------------------------|---------------------|
| `default` (this machine) | `third_party/o3b/src/configs/platform/custom/default_custom.yaml` | `default_custom_template.yaml` |
| `slurm` and everything defaulting to it (`slurm_lmbl40*`, `slurm_lmbh200*`, …) | `.../custom/slurm_custom.yaml` | `slurm_custom_template.yaml` |

Set at least `username`, `path_ws`, `path_home`, `path_datasets_raw`,
`path_datasets_preprocess` and `path_exps`. Check what actually resolved before
submitting anything:

```bash
o3b platform status -p slurm_lmbl40_morpheus --configs
```

---

## Credentials

Credentials live in **one** gitignored file, shared by every platform:

```
third_party/o3b/src/configs/platform/credentials/custom/default_custom.yaml
```

Create it from `default_custom_template.yaml` next to it. The tracked
`credentials/default.yaml` holds the same keys with `"..."` placeholders, which
every consumer treats as *absent* — so an unfilled key is never passed on (a
placeholder would shadow the credential the tool would otherwise find and fail
with a confusing auth error).

```yaml
github:
  token: "ghp_…"
huggingface:
  token: "hf_…"
wandb:
  api_key: "…"
opendatalab:
  username: "…"
  password: "…"
kaggle:
  username: "…"
  key: "…"
weights:
  dinov3_vitl16: "https://…signed-url…"
```

### When each one is actually required

| Key | Required for | Not needed for |
|-----|--------------|----------------|
| `github.token` | `o3b platform setup` — cloning this repo and its submodules on a cluster, which has no ssh key of yours | anything local; the local setup falls back to whatever your git is already authenticated with |
| `huggingface.token` | `o3b dataset hf-upload`, `o3b bench hf-upload` (write role, GenIntelLab member) | *reading* the published caches and checkpoints — the dataset repo and the model repo `GenIntelLab/HouseCorr3D` are both public |
| `wandb.api_key` | `o3b bench wbsync` on a cluster whose compute nodes cannot reach W&B (`wandb_mode: offline`) | a machine where `wandb login` has already written `~/.netrc` |
| `opendatalab.*`, `kaggle.*` | downloading raw dataset archives from those hosts | any workflow running off the sharded Hub caches |
| `weights.dinov3_*` | the DINOv3 backbones — gated, so the ablations reference signed URLs | the default DINOv2 backbone (`weights: default`, pulled from torch.hub) |

So: a fresh laptop that only browses the published data and evaluates the
published checkpoints needs **no credentials at all**. A cluster setup needs
`github.token`. Publishing needs `huggingface.token`.

Two things that regularly surprise:

- `credentials.huggingface.token` **outranks** any `huggingface-cli login` on
  the machine, and it is the only credential that reaches a `--remote` job
  (exported there as `HF_TOKEN`). Every upload prints the account and token role
  it is acting as — read that line before a bulk upload.
- The credentials file is gitignored, so a cluster checkout never carries it.
  That is what `o3b platform setup` (or `--creds-only`) ships separately; a
  cluster that was set up before you filled in a key keeps resolving it to the
  placeholder until you re-run with `--creds-only`.

---

## Other platforms

`third_party/o3b/src/configs/platform/` ships configs for the LMB SLURM cluster
(`slurm`, `slurm_lmbl40*`, `slurm_lmbh200*`, `slurm_l40`), JSC JUPITER
(`slurm_jupiter*`), `scratch`, and `default` (this machine). The `_<method>`
suffixed variants differ only in their `deps:` list, i.e. in which environment
the jobs land in. See [platform.md](platform.md) for what the fields mean and
which commands take `-p`.

---

## Troubleshooting

**`found no python3.10+ that can create a virtualenv`** — Debian/Ubuntu ship
`ensurepip` separately: `sudo apt install python3.12-venv`, or pass
`--python X.Y` / `--conda`.

**`no nvcc at …/bin/nvcc — CUDA extension builds will fail`** — point `--cuda`
at a real toolkit or use `--conda` to get one from conda. Only the compiled
extensions need it.

**`cuXXX has no torch 2.6.0 wheel index`** — the torch/pyg indices only publish
`cu118`, `cu124`, `cu126`, `cu128`. Pass `--cuda` at a supported version or set
`CUDA_VERSION=12.4` to build against 12.4 wheels.

**`Unknown method: XMethod`** — the entry points are stale; re-run `pip install
-e .`. As an escape hatch a config can name the module directly:
`method: {class_name: XMethod, method_module: pkg.mod}`.

**A cluster setup that fails minutes in with `line NNN: p: command not found`** —
that was a stale shared setup script; every submission now gets its own
`${path_ws}/setup_runs/<timestamp>/` directory, and a copy of every generated
script is kept locally under `~/.o3b/scripts/`.
