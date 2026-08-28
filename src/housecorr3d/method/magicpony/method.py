from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from housecorr3dv2.method.method import Method, register_method

logger = logging.getLogger(__name__)

# NCDS side length convention shared with MorpheusMethod / the GenPose2 OD3D_Model:
# mesh verts are canonicalised so the max object extent spans this.
_OBJ_SIZE_NCDS = 2.0

# cam_raw ← cam_mp: maps MagicPony's own (nvdiffrast/GL-style) camera into the
# raw OpenCV convention (+Z forward) — the same matrix and role as in the od3d
# MagicPony6D reference, whose CAM_TFORM_CAM_MP @ w2c is MagicPony's pose in
# the od3d raw/CV convention (the analogue of GenPose2's raw `pred`).  The
# dataset GL convention is then reached via the configurable
# cam_tform4x4_cam_raw, mirroring configs/model/genpose2.yaml:
#   final = cam_tform4x4_cam_raw @ pred_raw @ inv(obj_gl_tform4x4_obj_magicpony)
_CAM_TFORM_CAM_MP = torch.tensor(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
)


class _FeatmapEncoderAdapter:
    """Adapts an o3b ``OD3D_Model`` (``forward(frames_gt, frames_pred)``) to the
    plain-tensor ``forward(x).featmap`` interface the ``magicpony`` package's
    ``encoder_featmap`` constructor argument expects.
    """

    def __init__(self, model):
        self._model = model
        self.rgb_normalizor = None  # set by caller (torchvision Normalize)
        self.pca_V = None

    def forward(self, x: torch.Tensor):
        frames_gt = SimpleNamespace(rgb=x)
        _, frames_pred = self._model.forward(frames_gt=frames_gt, frames_pred=None)
        return frames_pred

    def eval(self):
        self._model.eval()
        return self

    def to(self, device):
        self._model.to(device)
        return self


@register_method("MagicPonyMethod")
class MagicPonyMethod(Method):
    """Wraps MagicPony (per-category single-view articulated shape-and-pose
    reconstruction, https://github.com/elliottwu/MagicPony) as a housecorr3dv2
    ``Method``.

    Reference implementation: ``od3d.methods.magicpony6d.method.MagicPony6D``.
    Unlike that reference (which drives a whole ``od3d`` benchmark epoch loop),
    this class runs single-frame inference through ``magicpony``'s own
    ``Trainer``/``MagicPony`` classes and writes the housecorr3dv2 per-batch
    contract (``{prefix}pred_cam_tform4x4_obj`` / ``{prefix}pred_obj_size3d`` /
    ``{prefix}pred_mesh``), one lazily-loaded ``Trainer`` per category.

    For each frame, MagicPony predicts a mesh + a pose in its own synthetic
    camera. The mesh is first rotated from MagicPony's DMTet frame into the
    canonical GL object frame (``obj_gl_tform4x4_obj_magicpony``, the same
    fixed rotation MorpheusMethod applies via its own
    ``obj_gl_tform4x4_obj_morpheus``), with the pose compensated to match, then
    canonicalised to the NCDS convention used across this repo (centered, max
    extent == 2, i.e. verts in [-1, 1]). Since MagicPony reconstructs shape and
    viewpoint from a single RGB crop only, its own translation/scale estimate
    is a rough guess; a pose predictor
    such as GenPose2 (an RGB-D pose+size regressor already wired into o3b as an
    ``OD3D_Model``) can optionally be enabled to provide a metrically-grounded
    translation and per-axis object size.

    Output convention (identical to MorpheusMethod, and what CamCrsp3DNNTask
    consumes): ``pred_mesh`` verts stay in NCDS units, and
    ``pred_cam_tform4x4_obj`` is the NCDS pose ``[s·R | t_metric]`` with the
    uniform NCDS→metric scale ``s = max(obj_size3d) / 2`` embedded in its
    linear part — never in the mesh verts. With GenPose2 enabled the pose uses
    MagicPony's rotation, GenPose2's translation, and GenPose2's size for
    ``s`` / ``pred_obj_size3d``; without it, MagicPony's own raw scale (in its
    synthetic-camera units) is folded into the pose instead. Toggle via
    ``genpose2.enabled`` in the method config.
    """

    def __init__(
        self,
        categories: list,
        magicpony: Optional[dict] = None,
        model_featmap: Optional[dict] = None,
        checkpoints_cats: Optional[dict] = None,
        genpose2: Optional[dict] = None,
        obj_gl_tform4x4_obj_magicpony: Optional[list] = None,
        cam_tform4x4_cam_raw: Optional[list] = None,
        device: str = "cuda:0",
        **kwargs,
    ):
        self.device = device
        self.categories = list(categories)
        self.cat_to_idx = {c: i for i, c in enumerate(self.categories)}

        self._magicpony_cfg = dict(magicpony) if magicpony else {}
        self._checkpoints_cats = dict(checkpoints_cats) if checkpoints_cats else {}
        self._trainers: dict = {}  # category -> magicpony.Trainer, built lazily

        # obj_gl ← obj_magicpony: maps MagicPony's own DMTet mesh frame into the
        # canonical (GL) object frame; same fixed rotation MorpheusMethod applies
        # to its DMTet mesh via obj_gl_tform4x4_obj_morpheus (and GenPose2 via
        # obj_gl_tform4x4_obj_gp2).
        self.obj_gl_tform4x4_obj_magicpony = (
            torch.tensor(obj_gl_tform4x4_obj_magicpony, dtype=torch.float32, device=device)
            if obj_gl_tform4x4_obj_magicpony is not None else None
        )

        # cam_gl ← cam_raw: re-expresses the raw (OpenCV, +Z forward) camera pose
        # in the dataset's GL cam_tform4x4_obj convention — same matrix and role
        # as cam_tform4x4_cam_raw in configs/model/genpose2.yaml.
        self.cam_tform4x4_cam_raw = (
            torch.tensor(cam_tform4x4_cam_raw, dtype=torch.float32, device=device)
            if cam_tform4x4_cam_raw is not None else None
        )

        # ── DINOv2 featmap encoder feeding magicpony's forward_for_shape_and_pose.
        # Only used there to fill the (otherwise-unused-at-inference) DINO
        # reconstruction target when dino_feat_im is None, but is dereferenced
        # unconditionally, so it must be a working model.
        from o3b.model.model import build_model
        from torchvision.transforms.transforms import Normalize

        model_featmap_cfg = dict(model_featmap) if model_featmap else {}
        model_featmap_cfg.setdefault("class_name", "DINOv2")
        # magicpony applies its own Normalize before calling us; avoid double-normalising.
        model_featmap_cfg.setdefault("transform_rgb_uint8_to_float", False)
        model_featmap_cfg.setdefault("transform_rgb_normalize", False)
        dinov2 = build_model(OmegaConf.create(model_featmap_cfg))
        dinov2.to(device)
        dinov2.eval()
        self.model_featmap = _FeatmapEncoderAdapter(dinov2)
        self.model_featmap.rgb_normalizor = Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        )

        # ── optional GenPose2 translation/size refinement ───────────────────
        genpose2_cfg = dict(genpose2) if genpose2 else {}
        self.genpose2_enabled = bool(genpose2_cfg.get("enabled", False))
        self.genpose2_model = None
        if self.genpose2_enabled:
            from o3b.model.model import OD3D_Model

            self.genpose2_model = OD3D_Model.create_from_config_or_name(
                dict(genpose2_cfg.get("model", {}) or {"model_name": "genpose2"})
            )
            self.genpose2_model.to(device)
            self.genpose2_model.eval()

    # ── lazy per-category MagicPony trainer ─────────────────────────────────

    def _get_trainer(self, category: str):
        if category in self._trainers:
            return self._trainers[category]

        from magicpony import setup_runtime, Trainer, MagicPony

        ckpt = self._checkpoints_cats.get(category)
        # checkpoints_cats values follow the repo-wide convention of pointing at a
        # file inside the run directory (e.g. .../<run_name>/nemo.ckpt); magicpony's
        # own Trainer.load_checkpoint globs *.pth inside a checkpoint_dir, so we
        # only need the parent directory here.
        checkpoint_dir = str(Path(str(ckpt)).parent) if ckpt else "results"

        cfgs = dict(self._magicpony_cfg)
        cfgs.update(
            seed=0,
            gpu=None,
            device=self.device,
            checkpoint_dir=checkpoint_dir,
            train_data_dir=cfgs.get("train_data_dir", "") or "",
            val_data_dir=cfgs.get("val_data_dir", "") or "",
            num_workers=cfgs.get("num_workers", 0),
            batch_size=cfgs.get("batch_size", 1),
            use_logger=False,
            archive_code=False,
            resume=False,
        )
        cfgs = setup_runtime(cfgs)

        trainer = Trainer(
            cfgs,
            MagicPony,
            train_dataloader="not None",
            val_dataloader="not None",
            encoder_featmap=self.model_featmap,
        )
        trainer.model.to(self.device)
        trainer.model.set_eval()
        epoch, total_iter = trainer.load_checkpoint(load_optim=False)
        trainer.epoch = epoch
        trainer.total_iter = total_iter
        if epoch == 0:
            logger.warning(
                f"MagicPonyMethod: no checkpoint found for '{category}' in {checkpoint_dir}; "
                "using randomly-initialised weights."
            )

        self._trainers[category] = trainer
        return trainer

    # ── per-side inference ────────────────────────────────────────────────

    def _predict_side(self, batch, prefix: str) -> None:
        rgb         = getattr(batch, f"{prefix}rgb", None)
        cam_intr4x4 = getattr(batch, f"{prefix}cam_intr4x4", None)
        category    = getattr(batch, f"{prefix}category", None)
        depth       = getattr(batch, f"{prefix}depth", None)
        fo_mask     = getattr(batch, f"{prefix}fo_mask", None)
        depth_mask  = getattr(batch, f"{prefix}depth_mask", None)
        if rgb is None or cam_intr4x4 is None:
            return

        from o3b.cv.geometry.objects3d.meshes.meshes import Meshes
        from o3b.cv.geometry.transform import tform4x4, inv_tform4x4
        from o3b.data.datatypes.mesh import Mesh as _Mesh

        B = rgb.shape[0]
        in_size = int(self._magicpony_cfg.get("in_image_size", 256))

        pred_poses, pred_sizes, pred_mesh_list = [], [], []

        for b in range(B):
            cat_id = int(category[b]) if category is not None else 0
            cat_name = self.categories[cat_id] if cat_id < len(self.categories) else self.categories[0]
            trainer = self._get_trainer(cat_name)

            rgb_b = rgb[b : b + 1].to(self.device).float()  # (1, 3, H, W) in [0, 1]
            rgb_mp = F.interpolate(rgb_b, size=(in_size, in_size), mode="bilinear", align_corners=False)

            if fo_mask is not None:
                mask_b = fo_mask[b : b + 1].to(self.device).float()
                if mask_b.dim() == 3:
                    mask_b = mask_b[:, None]
                mask_b = mask_b[:, :1]
            else:
                mask_b = torch.ones_like(rgb_b[:, :1])
            mask_mp = F.interpolate(mask_b, size=(in_size, in_size), mode="nearest")

            input_image = rgb_mp[:, None]  # 1 x 1 x 3 x H x W
            mask_gt     = mask_mp[:, None]  # 1 x 1 x 1 x H x W
            mask_dt     = torch.zeros(1, 1, 2, in_size, in_size, device=self.device)
            mask_valid  = torch.ones(1, 1, in_size, in_size, device=self.device)
            bbox        = torch.zeros(1, 1, 8, device=self.device)
            frame_idx   = torch.zeros(1, 1, dtype=torch.long, device=self.device)

            with torch.no_grad():
                (
                    num_frames, prior_shape, dino_net, shape, pose_raw, pose, mvp, w2c,
                    campos, texture, im_features, deformation, arti_params, light, forward_aux,
                ) = trainer.model.forward_for_shape_and_pose(
                    (input_image, mask_gt, mask_dt, mask_valid, None, bbox, None, None, None, None, frame_idx),
                    trainer.epoch,
                    total_iter=trainer.total_iter,
                    save_results=False,
                    save_dir=None,
                    is_training=False,
                )

                pred_mesh_mp = Meshes(verts=[shape.v_pos[0]], faces=[shape.t_pos_idx[0]])

                # pure rotation + translation mapping magicpony's raw (pre-canonicalisation)
                # mesh verts into camera space, built exactly as for GenPose2
                # (configs/model/genpose2.yaml): pred_raw = CAM_TFORM_CAM_MP @ w2c is
                # magicpony's pose in the raw CV convention (as in the od3d reference),
                # re-expressed in the dataset's GL convention via cam_tform4x4_cam_raw.
                # All factors are reflections/orthonormal, so no scale is introduced.
                cam_tform_cam_mp = _CAM_TFORM_CAM_MP.to(device=self.device, dtype=w2c.dtype)
                pure_pose_mp = tform4x4(cam_tform_cam_mp, w2c[0])
                if self.cam_tform4x4_cam_raw is not None:
                    pure_pose_mp = tform4x4(
                        self.cam_tform4x4_cam_raw.to(device=self.device, dtype=w2c.dtype),
                        pure_pose_mp,
                    )

                # 0) rotate the predicted mesh from MagicPony's own DMTet frame into the
                # canonical GL object frame (mirrors MorpheusMethod: same fixed rotation,
                # applied here to both the mesh verts and the pose so pred_mesh /
                # pred_obj_size3d / pred_cam_tform4x4_obj all end up consistently
                # expressed in that frame).
                if self.obj_gl_tform4x4_obj_magicpony is not None:
                    obj_gl_tform_obj_mp = self.obj_gl_tform4x4_obj_magicpony.to(
                        device=self.device, dtype=w2c.dtype
                    )
                    pred_mesh_mp.transf3d(objs_new_tform4x4_objs=obj_gl_tform_obj_mp[None])
                    pure_pose_mp = tform4x4(pure_pose_mp, inv_tform4x4(obj_gl_tform_obj_mp))

                raw_range = pred_mesh_mp.get_ranges()[0].detach()  # (3,) magicpony grid-unit extent

                # 1) always rescale the mesh to the repo-wide NCDS convention (centered,
                # max extent == _OBJ_SIZE_NCDS, i.e. verts range [-1, 1]).
                objscentric_tform = pred_mesh_mp.get_objscentric_tform4x4_objs()[0]
                pred_mesh_mp.transf3d(objs_new_tform4x4_objs=objscentric_tform[None])

                obj_size3d = raw_range
                final_pose = None

                if self.genpose2_enabled and self.genpose2_model is not None:
                    frames_gt = SimpleNamespace(
                        rgb=rgb[b : b + 1].to(self.device),
                        cam_intr4x4=cam_intr4x4[b : b + 1].to(self.device),
                        depth=depth[b : b + 1].to(self.device) if depth is not None else None,
                        fo_mask=fo_mask[b : b + 1].to(self.device) if fo_mask is not None else None,
                        depth_mask=depth_mask[b : b + 1].to(self.device) if depth_mask is not None else None,
                    )
                    try:
                        _, frames_pred = self.genpose2_model.forward(frames_gt=frames_gt, frames_pred=None)
                        transl_gp2 = frames_pred.cam_tform4x4_obj_ncds[0, :3, 3]
                        size_gp2 = frames_pred.obj_size3d[0].clamp(min=1e-6)

                        # 2) a pose predictor is present: emit an NCDS pose in the same
                        # [s·R | t_metric] form as MorpheusMethod and GenPose2's own
                        # cam_tform4x4_obj_ncds — magicpony's rotation, genpose2's metric
                        # translation, and the NCDS→metric scale s = max(size3d)/2 in the
                        # linear part. The mesh stays in NCDS units: the task poses
                        # NCDS-space geometry (mesh, bbox, GT kpts) with this pose, so the
                        # scale must live in the pose, not the verts.
                        scale1d = size_gp2.max() / _OBJ_SIZE_NCDS
                        final_pose = pure_pose_mp.clone()
                        final_pose[:3, :3] = pure_pose_mp[:3, :3] * scale1d
                        final_pose[:3, 3] = transl_gp2
                        obj_size3d = size_gp2
                    except Exception as e:
                        logger.warning(f"MagicPonyMethod: genpose2 failed ({prefix}b={b}): {e}")

                if final_pose is None:
                    # no (working) pose predictor: fold magicpony's own raw scale into the
                    # pose instead, so pose @ ncds_verts reproduces magicpony's own estimate.
                    final_pose = tform4x4(pure_pose_mp, inv_tform4x4(objscentric_tform))

            pred_poses.append(final_pose.detach())
            pred_sizes.append(obj_size3d.detach())

            verts = pred_mesh_mp.get_verts_with_mesh_id(0).float().detach().cpu()
            faces = pred_mesh_mp.get_faces_with_mesh_id(0).long().detach().cpu()
            pred_mesh_list.append(_Mesh(verts=verts, faces=faces))

        batch_device = rgb.device
        setattr(batch, f"{prefix}pred_cam_tform4x4_obj", torch.stack(pred_poses, dim=0).to(batch_device))
        setattr(batch, f"{prefix}pred_obj_size3d", torch.stack(pred_sizes, dim=0).to(batch_device))
        setattr(batch, f"{prefix}pred_mesh", pred_mesh_list)

    # ── forward ────────────────────────────────────────────────────────────

    def forward(self, batch, return_qualit: bool = False):
        is_pair = any(
            getattr(batch, f"src_{inp}", None) is not None
            for inp in ("rgb", "depth", "depth_mask", "fo_mask", "cam_intr4x4")
        )
        if is_pair:
            self._predict_side(batch, "src_")
            self._predict_side(batch, "trgt_")
        else:
            self._predict_side(batch, "")
        return batch
