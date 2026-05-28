from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="hc3d", description="HouseCorr3D CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate a task on a dataset")
    p_eval.add_argument(
        "--config", required=True, type=Path, metavar="YAML",
        help="Path to eval config YAML (with or without .yaml extension)",
    )

    args = parser.parse_args(argv)

    if args.command == "eval":
        _run_eval(args)


def _run_eval(args) -> None:
    import yaml
    import torch
    from torch.utils.data import DataLoader

    from od3d_basic.dataset.dataset import (
        DatasetConfig, build_dataset, ItemType, BatchType,
    )
    from od3d_basic.task.task import build_task
    from od3d_basic.data.datatypes.object import collate_object_pairs

    # ── load config ───────────────────────────────────────────────────────────
    config_path = args.config
    if config_path.suffix not in (".yaml", ".yml"):
        config_path = config_path.with_suffix(".yaml")
    if not config_path.exists():
        print(f"ERROR: config not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    # ── build dataset ─────────────────────────────────────────────────────────
    ds_cfg_dict = cfg["dataset"]
    dataset_cfg = DatasetConfig(
        class_name        = ds_cfg_dict["class_name"],
        path_raw          = Path(ds_cfg_dict["path_raw"])          if ds_cfg_dict.get("path_raw")          else None,
        path_preprocess   = Path(ds_cfg_dict["path_preprocess"])   if ds_cfg_dict.get("path_preprocess")   else None,
        split             = ds_cfg_dict.get("split", "train"),
        item_type         = ItemType(ds_cfg_dict.get("item_type", "object")),
        batch_type        = BatchType(ds_cfg_dict.get("batch_type", "frame_object")),
        scene_length      = ds_cfg_dict.get("scene_length", 8),
        mesh_type         = ds_cfg_dict.get("mesh_type", "default"),
        modalities        = set(ds_cfg_dict["modalities"])        if ds_cfg_dict.get("modalities")        else None,
        object_modalities = set(ds_cfg_dict["object_modalities"]) if ds_cfg_dict.get("object_modalities") else None,
        categories        = ds_cfg_dict.get("categories"),
        max_samples       = ds_cfg_dict.get("max_samples"),
        filter_has_kpts   = bool(ds_cfg_dict.get("filter_has_kpts", False)),
        extra             = ds_cfg_dict.get("extra", {}),
    )
    
    dataset = build_dataset(dataset_cfg)
    print(f"Dataset: {dataset_cfg.class_name}  ({len(dataset)} items)")

    eval_cfg   = cfg.get("eval", {})
    batch_size = eval_cfg.get("batch_size", 4)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_object_pairs,
        shuffle=False,
        num_workers=0,
    )

    # ── build task ────────────────────────────────────────────────────────────
    from omegaconf import OmegaConf
    task_cfg = OmegaConf.create(cfg["task"])
    task     = build_task(task_cfg)
    print(f"Task:    {cfg['task']['class_name']}")
    print(f"Eval:    batch_size={batch_size}  n_batches={len(loader)}\n")

    # ── eval loop ─────────────────────────────────────────────────────────────
    accum: dict[str, list] = {}
    n_samples = 0

    for batch_idx, batch in enumerate(loader):
        quant, _ = task(batch)

        B = (batch.src_obj_kpts3d.shape[0]
             if batch.src_obj_kpts3d is not None else batch_size)
        n_samples += B

        for metric_name, values in quant.mean().items():
            accum.setdefault(metric_name, []).append(values)

        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(loader):
            print(f"  [{batch_idx + 1:4d}/{len(loader)}]  samples={n_samples}", end="")
            for k, vals in accum.items():
                print(f"  {k}={sum(vals)/len(vals):.4f}", end="")
            print()

    # ── final summary ─────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"Results  ({n_samples} samples)")
    for k, vals in accum.items():
        print(f"  {k:<25} {sum(vals)/len(vals):.4f}")
