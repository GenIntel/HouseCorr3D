# Platforms

A *platform* is a YAML file in `third_party/o3b/src/configs/platform/` that says
where code, data and jobs live: an ssh host (or none, for this machine), a SLURM
partition and resource request, the workspace paths, and the dependency groups
whose environment the jobs run in. Every `o3b` command that can run somewhere
else takes `-p/--platform`.

```bash
o3b platform status -p slurm                     # what is queued / recently ran
o3b platform runi   -p slurm_lmbl40_morpheus     # interactive shell on a compute node
```

Installing on a platform is covered in [setup.md](setup.md); this file is about
what you do with one afterwards.

---

## Commands

### `status` — queue and history

```bash
o3b platform status -p slurm
o3b platform status -p slurm --hours 24          # widen the sacct window (default: 2)
o3b platform status -p slurm --configs           # print the resolved platform config first
```

Prints the live `squeue` for your `username`, then opens a curses overview of
the last `--hours` from `sacct`:

```
 SLURM overview · slurm · sommerl · last 2 h   [R] refresh  [K] kill  [Q] quit
 JobID   JobName                          State      ExitCode  Elapsed  Start  Partition
```

`↑`/`↓` navigate, `Enter`/`L` tails that job's log, `K` cancels it, `R`
refreshes, `Q` quits. States are coloured: red for `FAILED`/`TIMEOUT`/`OUT_OF_*`,
green for `COMPLETED`, yellow for everything else.

`--configs` is the quickest way to see what your custom overrides actually
resolved to — note that it dumps `credentials.*` in cleartext.

### `runi` — interactive shell on a compute node

```bash
o3b platform runi -p slurm_lmbl40_morpheus
o3b platform runi -p slurm_lmbl40_morpheus --forward 8080:8080
o3b platform runi -p slurm_jupiter_morpheus --pull
```

Allocates a node with the platform's resource request and drops you into
`srun --pty bash`, already inside the repo checkout with the right environment
activated: conda env or venv, `PATH_CUDA`, `HF_HOME`, the multiprocessing
variables (`MP_START_METHOD`, `MP_SHARING_STRATEGY`), `ulimit -n`, and any Lmod
`modules`. A plain `ssh` + `conda activate` does **not** reproduce this — several
of those are only read at process start, and `file_system` sharing additionally
needs `${CONDA_PREFIX}/lib` on `LD_LIBRARY_PATH` (missing it fails as "no
response from torch_shm_manager", not as a missing library).

`--forward LOCAL:REMOTE` polls `squeue` for the allocated node and opens
`ssh -L` to it in the background, which is how you reach a viser server started
inside the shell. `--pull` refreshes the remote checkout first (`setup
--pull-only`) and aborts without allocating if the pull fails — required on
`setup_on_login` platforms such as JUPITER, whose compute nodes cannot reach
GitHub and so never pull by themselves.

### `queue` — who is using the partition

```bash
o3b platform queue -p slurm_lmbl40_morpheus
o3b platform queue -p slurm --partition alldlc_gpu-rtx2080
o3b platform queue -p slurm --all-users
```

Per-job GPU / CPU / memory usage on the platform's partition, your jobs only
unless `--all-users`.

### `run` — submit one command

```bash
o3b platform run -p slurm_lmbl40 -c "nvidia-smi"
```

Wraps the command in an sbatch script built from the platform config and
submits it. This is the transport `o3b dataset index --remote`, `o3b dataset
init --remote` and `o3b bench rrun` use.

### `stop` — cancel jobs

```bash
o3b platform stop -p slurm_lmbl40_morpheus
o3b platform stop -p slurm_lmbl40_morpheus -y                        # no confirmation
o3b platform stop -p slurm_lmbl40_morpheus -j 29175478-29175502      # only this ID range
```

Cancels *your* jobs on the platform's configured partition.

### `setup` / `setupi` — install

```bash
o3b platform setup  -p slurm_lmbl40_morpheus
o3b platform setup  -p slurm_lmbl40_morpheus --pull-only
o3b platform setup  -p slurm_lmbl40_morpheus --creds-only
o3b platform setupi -p slurm_lmbl40_morpheus
```

See [setup.md](setup.md). `setupi` copies the setup script to an interactive
shell and prints it instead of running it, for debugging an install that fails
non-interactively.

Every generated script (sbatch wrappers, setup scripts, job preambles) is also
written to `~/.o3b/scripts/<timestamp>_<name>.sh`, and the remote copy lands in
`${path_ws}/setup_runs/<timestamp>/` — same timestamp, so the two sides can be
correlated after the fact.

---

## The configs

```
third_party/o3b/src/configs/platform/
  default.yaml                  # this machine (ssh: False)
  slurm.yaml                    # LMB cluster base — defaults to default.yaml
  slurm_lmbl40.yaml             # …+ L40S partition and its resource request
  slurm_lmbl40_morpheus.yaml    # …+ deps: [morpheus]
  slurm_jupiter*.yaml           # JSC JUPITER (aarch64, setup_on_login, offline wandb)
  scratch.yaml
  custom/                       # gitignored per-user overrides (see setup.md)
  credentials/                  # gitignored credentials (see setup.md)
```

They form a Hydra `defaults` chain — `slurm_lmbl40_morpheus` → `slurm_lmbl40` →
`slurm` → `default` — with an `optional custom@:` entry at each level so your
own paths override the tracked values without editing them. The `_<method>`
suffixed variants usually differ from their base *only* in `deps:`, which
decides which environment the jobs activate.

### Fields worth knowing

| Field | Meaning |
|-------|---------|
| `ssh` | ssh host alias from `~/.ssh/config`; `False` = run here |
| `username` | filters `squeue`/`sacct` and prefixes `scp` targets |
| `partition`, `walltime`, `node_count`, `gpu_count_per_node`, `cpu_count_per_gpu`, `ram_per_cpu` | the `#SBATCH` request. Keep `cpu_count_per_gpu × ram_per_cpu` at the partition's DefMemPerGPU — a larger `--mem` gets no more RAM per GPU, it just blocks the node and lengthens the queue |
| `nodes_exclude` | `#SBATCH --exclude`, for nodes with known hardware faults |
| `deps` | dependency groups → which env the jobs use (`-d/--deps` on `bench rrun` overrides it) |
| `use_conda`, `path_conda`, `python_version`, `torch_version`, `path_cuda`, `cuda_version` | how the environment is built and named |
| `path_ws`, `path_exps`, `path_models`, `path_home` | workspace, run directories (where checkpoints land), model cache |
| `path_datasets_raw`, `path_datasets_preprocess` | override the dataset configs' paths |
| `path_datasets_sshfs` | mount point for data that only exists elsewhere (`o3b dataset sshfs`); deliberately not `path_datasets_raw`, so a mount can never land on a partial local copy |
| `path_hf_home` | exported as `HF_HOME`. On the cluster this must be off `$HOME` (50 GB quota) and off node-local `/tmp` (the hub cache is content-addressed and lock-protected, so parallel per-category jobs share it safely) |
| `http_proxy` | LMB nodes reach the internet only through `tfproxy`; JSC routes directly and a proxy set there breaks every outbound request |
| `setup_on_login` | run setup on the login node — required where compute nodes have no internet |
| `modules` | Lmod modules loaded before anything else (JSC has no usable system python/git/CUDA) |
| `wandb_mode` | `offline` where the compute nodes cannot reach W&B; upload later with `o3b bench wbsync` |
| `mp_start_method`, `mp_sharing_strategy`, `nofile_limit` | applied at `import o3b`. `file_descriptor` (the torch default) dies mid-epoch on SLURM with "received 0 items of ancdata" because the soft `RLIMIT_NOFILE` is 1024; `file_system` passes `/dev/shm` names instead |
| `nccl_env`, `env` | exported by the job preamble before anything runs — NCCL transport selection for multi-GPU, and variables like `OMP_NUM_THREADS` that are only read at process start |
| `branch`, `pull`, `pull_submodules`, `skip_submodules` | what `platform setup` checks out |

### Which commands take `-p`

| Command | What the platform decides |
|---------|---------------------------|
| `o3b platform *` | the target cluster |
| `o3b dataset index/init/viz/hf-upload --remote` | where the job runs; without `--remote`, only which `path_datasets_*` are used |
| `o3b dataset sync-shard -s/-t` | the two ends of the copy |
| `o3b bench rrun` | where the jobs are submitted |
| `o3b bench rsync -p/-t`, `bench hf-upload -p` | where the checkpoints are read from / copied to |
| `o3b bench wbsync` | whose offline runs get uploaded |

---

## Syncing offline W&B runs

Platforms with `wandb_mode: offline` pile runs up in `<repo>/wandb/` where they
never reach the UI. `wbsync` uploads them from the login node, which does have
connectivity:

```bash
o3b bench wbsync -p slurm_jupiter -n           # classify, upload nothing
o3b bench wbsync -p slurm_jupiter              # upload, then reclaim disk
o3b bench wbsync -p slurm_jupiter --no-clean   # upload, keep everything
```

After uploading it cleans up by default, so offline runs do not grow without
bound. A run is deleted only once it is *over*: uploaded, and produced by a
SLURM job that is no longer queued — each offline run records its job id, so
this is checked against `squeue` rather than guessed from age. A run whose job is
still queued, one that has not been uploaded, and one whose state cannot be
established are all kept, and nothing on the server is ever touched.

```
  2 running, 3 pending, 46 done
    KEEP     offline-run-20260810_092431-4gr123d5   slurm job 1299711 still queued
    KEEP     offline-run-20260810_092702-zy5932ns   not uploaded yet
    would rm offline-run-20260807_171912-gq51znil   slurm job 1279152 finished
```

`--clean-old-hours N` adds a second guard, sparing anything that started less
than N hours ago. This needs credentials on the login node: either set
`credentials.wandb.api_key` and run `o3b platform setup --creds-only`, or
`wandb login` there once.
