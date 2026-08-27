from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf

from housecorr3dv2.method.method import Method, register_method

logger = logging.getLogger(__name__)

_FRAME_INPUTS = ("rgb", "depth", "depth_mask", "fo_mask", "cam_intr4x4", "category")

# NCDS side length: mesh verts are normalised so the max object extent spans this.
# Used to scale predicted (normalised) mesh verts into metric space via size3d.
_OBJ_SIZE_NCDS = 2.0


def _eval_angle(expr) -> float:
    """Evaluate a math expression string like 'math.pi * 2'."""
    if isinstance(expr, (int, float)):
        return float(expr)
    return float(eval(str(expr), {"math": math}))


def _build_sample_poses(sample_cfg: dict, dist: float = 5.0) -> torch.Tensor:
    """Build (N_poses, 4, 4) uniform spherical pose grid from config."""
    from o3b.cv.geometry.transform import transf4x4_from_spherical

    azim_cfg = sample_cfg.get("azim", {})
    elev_cfg = sample_cfg.get("elev", {})
    theta_cfg = sample_cfg.get("theta", {})

    def _linspace(cfg, default_min=0.0, default_max=2 * math.pi, default_steps=12):
        lo = _eval_angle(cfg.get("min", default_min))
        hi = _eval_angle(cfg.get("max", default_max))
        n = int(cfg.get("steps", default_steps))
        return torch.linspace(lo, hi, n)

    azims = _linspace(azim_cfg, 0.0, 2 * math.pi - 2 * math.pi / 12, 12)
    elevs = _linspace(elev_cfg, -math.pi / 6, math.pi / 3, 4)
    thetas = _linspace(theta_cfg, -math.pi / 6, math.pi / 6, 3)

    poses = []
    for azim in azims:
        for elev in elevs:
            for theta in thetas:
                p = transf4x4_from_spherical(
                    azim=azim, elev=elev, theta=theta, dist=torch.tensor(dist)
                )
                poses.append(p)
    return torch.stack(poses, dim=0)  # (N_poses, 4, 4)


@register_method("MorpheusMethod")
class MorpheusMethod(Method):
    """Simplified NeMo-style method.

    Predicts cam_tform4x4_obj and obj_size3d for each frame using:
    - A DINOv2 backbone (frozen) + optional ResNet head (trainable).
    - A per-category learnable vertex feature bank stored in ``self.meshes``
      (an o3b ``Meshes`` / OD3D_Objects3D instance).
    - Pose estimation via spherical sampling + feature similarity scoring,
      or via a plugged-in OD3D_Model (e.g. GenPose2), followed by EPnP refinement.
    - Training: appearance loss (NLL/cross-entropy) between projected image
      features and bank features, using GT poses from the training dataset
      embedded in the method config.
    """

    def __init__(
        self,
        model: dict,
        categories: list,
        objects3d: Optional[dict] = None,
        pose_estimator: Optional[dict] = None,
        checkpoints_cats: Optional[dict] = None,
        train: Optional[dict] = None,
        train_dataset: Optional[dict] = None,
        obj_gl_tform4x4_obj_morpheus: Optional[list] = None,
        instance_deform_net: Optional[dict] = None,
        mesh_ncds_rescale: bool = True,
        mesh_ncds_recenter: bool = True,
        device: str = "cuda:0",
        **kwargs,
    ):
        from o3b.model.model import OD3D_Model, build_model
        from o3b.cv.geometry.objects3d.meshes.meshes import Meshes
        from o3b import ddp

        # Under torchrun every rank of a node sees all of its GPUs, so the
        # config's `device: cuda:0` has to become this rank's cuda:LOCAL_RANK.
        # Outside a torchrun launch this returns the configured device as-is.
        device = ddp.resolve_device(device)
        self.device = device
        self.categories = list(categories)
        self.cat_to_idx = {c: i for i, c in enumerate(self.categories)}

        # ── feature model (backbone, or SequentialModel of backbone + head) ─
        self.model = build_model(OmegaConf.create(dict(model)))
        self.model.to(device)

        feat_dim = getattr(self.model, "out_dim", None)

        # ── mesh feature bank (OD3D_Objects3D / Meshes / DMTet) ───────────
        objects3d_kwargs = dict(objects3d) if objects3d else {}
        objects3d_class_name = objects3d_kwargs.pop("class_name", "Meshes")

        # Override feat_dim=0 (sentinel: "use model output dim")
        if feat_dim is not None and objects3d_kwargs.get("feat_dim", 0) == 0:
            objects3d_kwargs["feat_dim"] = feat_dim

        # fpaths_meshes / fpaths_meshes_tforms from config: treat None/"None" as per-category None lists
        def _to_fpath_list(val):
            if val is None or str(val).lower() == "none":
                return [None] * len(self.categories)
            return list(val)

        fpaths_meshes = _to_fpath_list(objects3d_kwargs.pop("fpaths_meshes", None))
        fpaths_meshes_tforms = _to_fpath_list(objects3d_kwargs.pop("fpaths_meshes_tforms", None))

        if objects3d_class_name == "DMTet":
            from o3b.cv.geometry.objects3d.dmtet.dmtet import DMTet
            objects3d_cls = DMTet
        else:
            objects3d_cls = Meshes

        # DictConfig values (e.g. instance_deform_net_config) must stay as DictConfig
        objects3d_cfg = OmegaConf.create(objects3d_kwargs)
        objects3d_resolved = OmegaConf.to_container(objects3d_cfg, resolve=True)
        self.meshes = objects3d_cls.read_from_ply_files(
            fpaths_meshes=fpaths_meshes,
            fpaths_meshes_tforms=fpaths_meshes_tforms,
            **{k: OmegaConf.create(v) if isinstance(v, dict) else v
               for k, v in objects3d_resolved.items()},
        )
        self.meshes.to(device)

        # ── pose estimator ─────────────────────────────────────────────────
        pose_estimator = dict(pose_estimator) if pose_estimator else {}
        self.pose_est_method = pose_estimator.get("method", "sample_uniform")
        self.pose_est_sample_uniform_cfg = pose_estimator.get("sample_uniform", {})
        self.pose_est_sample_nn_pnp_cfg = pose_estimator.get("sample_nn_pnp", {})
        self.pose_est_epnp3d2d_cfg = pose_estimator.get("epnp3d2d", {})
        self.pose_est_refine_cfg = pose_estimator.get("refine", {})

        self.pose_model: Optional[OD3D_Model] = None
        # Note: `method: model` with the `model:` block commented out (oracle mode)
        # leaves pose_estimator["model"] as None → keep pose_model None and use GT pose.
        # The model itself (e.g. GenPose2) is built lazily on first forward() use:
        # it is only needed for evaluation, and training must not pay its load cost.
        self._pose_model_cfg: Optional[dict] = None
        if self.pose_est_method == "model" and pose_estimator.get("model") is not None:
            self._pose_model_cfg = dict(pose_estimator["model"])

        # obj_gl ← obj_morpheus: maps the DMTet mesh frame → canonical (GL) object
        # frame; applied to the predicted mesh before placing it in camera space.
        self.obj_gl_tform4x4_obj_morpheus = (
            torch.tensor(obj_gl_tform4x4_obj_morpheus, dtype=torch.float32, device=device)
            if obj_gl_tform4x4_obj_morpheus is not None else None
        )

        # ── instance deformation head (NeMo inst_def6d) ─────────────────────
        # head = CoordMLP (pts + latent → 6D affine per vert); head.resnet encodes
        # the backbone featmap → 256-d latent.  Keys match the NeMo checkpoint
        # (meshes_feats.instance_deform_net.head.{nets,resnet}.*).
        self.instance_deform_head = None
        self.instance_deform_affine = True
        idn_cfg = dict(instance_deform_net) if instance_deform_net else None
        if idn_cfg and idn_cfg.get("enabled", True):
            from o3b.model.model import build_model as _build_model
            head = _build_model(OmegaConf.create(dict(idn_cfg["head"])))
            head.resnet = _build_model(OmegaConf.create(dict(idn_cfg["resnet"])))
            self.instance_deform_head = head.to(device).eval()
            self.instance_deform_affine = bool(idn_cfg.get("affine", True))

        # ── predicted-mesh NCDS normalisation ───────────────────────────────
        # pred_cam_tform4x4_obj is an NCDS pose, so the verts it poses must be
        # NCDS. The deform head above moves both the extent and the centre of
        # the canonical verts, so renormalise (longest side → 2, AABB centre →
        # origin) before pred_mesh leaves this method.
        self.mesh_ncds_rescale  = bool(mesh_ncds_rescale)
        self.mesh_ncds_recenter = bool(mesh_ncds_recenter)

        # ── training config ─────────────────────────────────────────────────
        self.train_cfg = dict(train) if train else {}
        # training dataset config lives in train.dataset_train (dataset_name +
        # overrides); the dataset itself is created lazily on first training
        # use, like the pose model. Legacy `train_dataset` kwarg still accepted.
        self.train_dataset_cfg = (
            dict(self.train_cfg["dataset_train"])
            if self.train_cfg.get("dataset_train")
            else (dict(train_dataset) if train_dataset else None)
        )
        self._dataset_train = None

        # ── checkpoint loading ───────────────────────────────────────────────
        # The bench runner trains (via needs_training) while the loaded
        # checkpoint's epoch is below train.epochs. ckpt_epoch is the epoch a
        # morpheus-native checkpoint was saved at; None means externally /
        # fully trained (e.g. NeMo ckpts) → eval-only.
        self.has_checkpoints = False
        self.ckpt_epoch: Optional[int] = None
        # verts the instance-deform head expects, when a NeMo checkpoint pins
        # them to the DMTet (obj_morpheus) frame; None → the head runs on the
        # meshes' current (canonical GL) verts, which is what native training
        # trained it on.
        self._verts_obj_morpheus: Optional[torch.Tensor] = None
        if checkpoints_cats:
            self._load_checkpoints(checkpoints_cats)

        # Inference mode, like NeMo's __init__ (od3d.methods.nemo.method: net /
        # net_pose / meshes .eval() right after load_checkpoint_params).  The
        # NeMo branch of _load_checkpoints has already re-marched the mesh and
        # rotated it into obj_gl — re-marching now would undo that rotation.
        self._set_eval_mode(update_meshes=self._verts_obj_morpheus is None)

    # ── train / eval mode ──────────────────────────────────────────────────
    # NeMo switches every sub-module explicitly at each phase boundary
    # (od3d.methods.nemo.method: __init__, test(), train_epoch()).  This method
    # has no test() — the bench runner calls train_method() and then forward()
    # — so the switch happens at construction and around training instead.

    def _set_eval_mode(self, update_meshes: bool = True) -> None:
        """Put model, deform head and meshes into inference mode.

        ``meshes.eval()`` is more than a flag flip: DMTet.eval() re-marches
        verts / faces / feats from the SDF and feature MLPs (see
        DMTet_x_Gaussians.eval).  Those tensors are *not* in the state dict —
        only the implicit MLPs are — so this is what makes a loaded checkpoint's
        geometry take effect, exactly as NeMo's post-load eval() does.  It also
        drops the training-time tet jitter and the grad graph, so the same
        checkpoint scores the same whether it was just trained or just loaded.
        ``update_meshes=False`` keeps verts a caller has already posed itself.
        """
        self.model.eval()
        if self.instance_deform_head is not None:
            self.instance_deform_head.eval()
        if update_meshes:
            self.meshes.eval()
        else:
            self.meshes.train(False)

    def _set_train_mode(self) -> None:
        """Counterpart of :meth:`_set_eval_mode` (NeMo train_epoch)."""
        self.model.train()
        if self.instance_deform_head is not None:
            self.instance_deform_head.train()
        # cached renderings belong to the geometry the epoch is about to change
        if hasattr(self.meshes, "del_pre_rendered"):
            self.meshes.del_pre_rendered()
        self.meshes.train()

    def _get_pose_model(self) -> "OD3D_Model":
        """Build the pose model (e.g. GenPose2) on first use and cache it.

        Deferred out of __init__ so that training runs never load it — the
        pose model is only used by forward() during evaluation.
        """
        if self.pose_model is None and self._pose_model_cfg is not None:
            from o3b.model.model import OD3D_Model
            self.pose_model = OD3D_Model.create_from_config_or_name(
                dict(self._pose_model_cfg)
            )
        return self.pose_model

    def _get_dataset_train(self):
        """Build the training dataset on first use and cache it.

        Mirrors _get_pose_model: only the config (train.dataset_train) is
        stored at init; the dataset is created by dataset_name + overrides
        when training actually runs.
        """
        if self._dataset_train is None and self.train_dataset_cfg:
            from o3b.dataset.dataset import build_dataset_from_config_or_name
            self._dataset_train = build_dataset_from_config_or_name(
                dict(self.train_dataset_cfg)
            )
            logger.info(
                f"MorpheusMethod: train dataset ({len(self._dataset_train)} items)"
            )
        return self._dataset_train

    # ── checkpoint I/O ────────────────────────────────────────────────────

    def _load_checkpoints(self, checkpoints_cats: dict) -> None:
        """Load per-category checkpoints into meshes and model.

        Supports two formats:
        - Morpheus native: ``{'meshes': state_dict, 'model': state_dict}``
        - NeMo format:     ``{'net_state_dict': ..., 'meshes_feats': ...}``
          NeMo keys are prefixed 'backbone.' / 'head.' and loaded into the
          corresponding sub-models of a SequentialModel (index 0 / 1…).

        A checkpoint named for a category being evaluated must load: a missing
        file, an unreadable one or an unrecognised format raises instead of
        warning, because continuing would evaluate an untrained model and
        report its metrics under the method's name. Categories not being
        evaluated, and categories mapped to an empty path, are skipped.
        (Training a category for the first time therefore runs *without* a
        ckpts/ ablation — the checkpoint it writes is what a later run selects.)
        """
        from pathlib import Path
        from collections import OrderedDict
        from o3b.checkpoints import is_hf_checkpoint, resolve_checkpoint
        from o3b.model.sequential.model import SequentialModel

        for cat, fpath in checkpoints_cats.items():
            if cat not in self.cat_to_idx:
                continue
            if not fpath:
                continue
            # an hf:// value (ckpts/*_hf.yaml) is downloaded and cached here;
            # a filesystem path comes back unchanged
            if is_hf_checkpoint(fpath):
                logger.info(f"MorpheusMethod: fetching checkpoint for '{cat}' from {fpath}")
            p = Path(resolve_checkpoint(fpath))
            if not p.exists():
                raise FileNotFoundError(
                    f"MorpheusMethod: checkpoint not found for '{cat}': {fpath}\n"
                    f"The path is built from the ckpts/ ablation's run name, which "
                    f"must be the name of the bench run that trained this category "
                    f"(that run wrote its checkpoints to "
                    f"${{platform.path_exps}}/<its own run name>/morpheus.ckpt). "
                    f"To use the published checkpoints instead of a local sweep, "
                    f"swap the ckpts/ ablation for its _hf variant, or fetch them "
                    f"with `o3b bench rsync`."
                )
            try:
                ckpt = torch.load(str(p), map_location="cpu", weights_only=False)
            except Exception as e:
                raise RuntimeError(
                    f"MorpheusMethod: checkpoint for '{cat}' could not be read "
                    f"({fpath}): {e}"
                ) from e

            if "meshes" in ckpt:
                # Morpheus native format
                self.meshes.load_state_dict(ckpt["meshes"])
                self.meshes.to(self.device)
                if "model" in ckpt and ckpt["model"] is not None:
                    self.model.load_state_dict(ckpt["model"])
                if (ckpt.get("instance_deform_head") is not None
                        and self.instance_deform_head is not None):
                    self.instance_deform_head.load_state_dict(
                        ckpt["instance_deform_head"],
                    )
                    self.instance_deform_head.to(self.device)
                # epoch the checkpoint was trained to (None on older ckpts →
                # treated as fully trained)
                self.ckpt_epoch = (int(ckpt["epoch"])
                                   if ckpt.get("epoch") is not None else None)

            elif "net_state_dict" in ckpt:
                # NeMo format: backbone.* and head.* prefixes map to sub-models
                net_sd = ckpt["net_state_dict"]
                sub_models = (
                    list(self.model.models)
                    if isinstance(self.model, SequentialModel)
                    else [self.model]
                )
                # NeMo prefixes correspond to sub-models in order
                prefixes = ["backbone.", "head."] + [f"model_{i}." for i in range(2, len(sub_models))]
                for sub_model, prefix in zip(sub_models, prefixes):
                    sub_sd = OrderedDict(
                        (k[len(prefix):], v) for k, v in net_sd.items() if k.startswith(prefix)
                    )
                    if not sub_sd:
                        continue
                    try:
                        # strict=False: NeMo head ckpt includes an fc layer (CLS-token
                        # projection) that ResNetHead omits when fc_enabled=False.
                        missing, unexpected = sub_model.load_state_dict(sub_sd, strict=False)
                        if unexpected:
                            logger.debug(f"MorpheusMethod: unexpected keys for '{cat}' ({prefix}): {unexpected}")
                        logger.info(f"MorpheusMethod: loaded {prefix[:-1]} from NeMo ckpt for '{cat}'")
                    except Exception as e:
                        raise RuntimeError(
                            f"MorpheusMethod: {prefix[:-1]} load failed for '{cat}' "
                            f"({fpath}): {e}"
                        ) from e

                # Full meshes state from meshes_feats: DMTet geometry (sdf_coordmlps),
                # vertex feature bank (feat_coordmlps), _feat_clutter, deform net, …
                # Loading only _feat_clutter would leave the SDF at init → sphere mesh.
                meshes_feats = ckpt.get("meshes_feats", {})
                if meshes_feats:
                    try:
                        missing, unexpected = self.meshes.load_state_dict(
                            meshes_feats, strict=False
                        )
                        self.meshes.to(self.device)
                        if unexpected:
                            logger.debug(f"MorpheusMethod: unexpected meshes keys for '{cat}': {unexpected}")
                        if missing:
                            logger.debug(f"MorpheusMethod: missing meshes keys for '{cat}': {missing}")
                        # Verts/faces/feats are cached from marching tets at init;
                        # re-extract them from the freshly loaded SDF / feat MLPs.
                        if hasattr(self.meshes, "update_verts"):
                            self.meshes.update_verts()
                            # Keep the raw DMTet-frame verts: the instance deform
                            # net was trained on obj_morpheus coordinates.
                            self._verts_obj_morpheus = self.meshes.verts.detach().clone()
                            # Rotate the predicted mesh from the DMTet (obj_morpheus)
                            # frame into the canonical GL object frame, so every
                            # consumer (render_batch overlay, pred_mesh, batch.meshes,
                            # pose scoring) operates on obj_gl verts.
                            if self.obj_gl_tform4x4_obj_morpheus is not None:
                                from o3b.cv.geometry.transform import transf3d_broadcast
                                _T = self.obj_gl_tform4x4_obj_morpheus.to(
                                    device=self.meshes.verts.device,
                                    dtype=self.meshes.verts.dtype,
                                )
                                self.meshes.verts = transf3d_broadcast(
                                    self.meshes.verts.detach(), _T
                                )

                        # Instance deformation head weights (CoordMLP + resnet encoder)
                        if self.instance_deform_head is not None:
                            _prefix = "instance_deform_net.head."
                            idn_sd = OrderedDict(
                                (k[len(_prefix):], v) for k, v in meshes_feats.items()
                                if k.startswith(_prefix)
                            )
                            if idn_sd:
                                try:
                                    missing, unexpected = self.instance_deform_head.load_state_dict(
                                        idn_sd, strict=False,
                                    )
                                    self.instance_deform_head.to(self.device)
                                    if missing:
                                        logger.warning(f"MorpheusMethod: instance_deform missing keys for '{cat}': {missing}")
                                    if unexpected:
                                        logger.debug(f"MorpheusMethod: instance_deform unexpected keys for '{cat}': {unexpected}")
                                    logger.info(f"MorpheusMethod: loaded instance_deform_net from NeMo ckpt for '{cat}'")
                                except Exception as e:
                                    raise RuntimeError(
                                        f"MorpheusMethod: instance_deform load failed "
                                        f"for '{cat}' ({fpath}): {e}"
                                    ) from e
                            else:
                                logger.warning(f"MorpheusMethod: no instance_deform_net keys in ckpt for '{cat}'")
                        logger.info(f"MorpheusMethod: loaded meshes_feats from NeMo ckpt for '{cat}'")
                    except Exception as e:
                        raise RuntimeError(
                            f"MorpheusMethod: meshes_feats load failed for '{cat}' "
                            f"({fpath}): {e}"
                        ) from e
            else:
                raise RuntimeError(
                    f"MorpheusMethod: unrecognised checkpoint format for '{cat}' "
                    f"({fpath}; keys: {list(ckpt.keys())[:5]}) — expected a native "
                    f"checkpoint ('meshes') or a NeMo one ('net_state_dict')"
                )

            logger.info(f"MorpheusMethod: loaded checkpoint for '{cat}' from {fpath}")
            self.has_checkpoints = True

    def needs_training(self) -> bool:
        """Whether the bench runner should call train_method before eval.

        True when a train dataset is configured and there is no checkpoint,
        or the checkpoint's saved epoch is below train.epochs (resume).
        Checkpoints without an epoch (NeMo / older native format) count as
        fully trained.
        """
        if not self.train_dataset_cfg:
            return False
        if not self.has_checkpoints:
            return True
        if self.ckpt_epoch is None:
            return False
        return self.ckpt_epoch < int(self.train_cfg.get("epochs", 40))

    def save_checkpoint(self, path: str, epoch: Optional[int] = None) -> None:
        """Save meshes (feature bank), model state, and the epoch trained to."""
        import os
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "meshes": self.meshes.state_dict(),
                "model": self.model.state_dict(),
                # trained alongside the rest whenever the deform regularizers
                # are active — must round-trip or training restarts from init
                "instance_deform_head": (
                    self.instance_deform_head.state_dict()
                    if self.instance_deform_head is not None else None
                ),
                "epoch": epoch,
            },
            path,
        )
        logger.info(f"MorpheusMethod: saved checkpoint to {path} (epoch={epoch})")

    # ── feature extraction ─────────────────────────────────────────────────

    def _extract_featmap(self, rgb: torch.Tensor) -> torch.Tensor:
        """Extract L2-normalised feature map from RGB image via self.model."""
        return self._extract_featmaps(rgb)[0]

    def _extract_featmaps(self, rgb: torch.Tensor):
        """Run the sequential model, returning (final L2-normalised featmap,
        backbone featmap).  The backbone featmap conditions the instance
        deformation head."""
        from o3b.model.sequential.model import SequentialModel
        frames_gt = SimpleNamespace(rgb=rgb.to(self.device))
        frames_pred = None
        backbone_fm = None
        models = (list(self.model.models)
                  if isinstance(self.model, SequentialModel) else [self.model])
        for i, m in enumerate(models):
            frames_gt, frames_pred = m.forward(frames_gt=frames_gt, frames_pred=frames_pred)
            if i == 0:
                backbone_fm = frames_pred.featmap
        return F.normalize(frames_pred.featmap, dim=1), backbone_fm

    # ── pose estimation helpers ────────────────────────────────────────────

    def _sample_poses(self) -> torch.Tensor:
        """Return (N_poses, 4, 4) candidate poses on a spherical grid."""
        return _build_sample_poses(self.pose_est_sample_uniform_cfg).to(self.device)

    def _score_poses(
        self,
        featmap: torch.Tensor,
        cam_intr4x4: torch.Tensor,
        img_h: int,
        img_w: int,
        cat_idx: int,
        candidate_poses: torch.Tensor,
    ) -> torch.Tensor:
        """Score each candidate pose by feature similarity.

        Args:
            featmap: (F, H_f, W_f) single-sample feature map.
            cam_intr4x4: (4, 4) camera intrinsics.
            img_h / img_w: original image resolution.
            cat_idx: mesh / category index.
            candidate_poses: (N_poses, 4, 4).

        Returns:
            scores: (N_poses,) mean feature similarity per pose.
        """
        from o3b.cv.geometry.transform import proj3d2d_tform4x4_intr4x4_broadcast

        verts = self.meshes.get_verts_with_mesh_id(cat_idx)  # (V, 3)
        bank = F.normalize(self.meshes.get_feats_with_mesh_id(cat_idx), dim=-1)  # (V, F)

        N = candidate_poses.shape[0]
        V = verts.shape[0]
        F_dim = featmap.shape[0]
        H_f, W_f = featmap.shape[1], featmap.shape[2]

        # Project verts for all poses: (N, V, 2)
        verts2d = proj3d2d_tform4x4_intr4x4_broadcast(
            pts3d=verts.unsqueeze(0),                  # (1, V, 3)
            tform4x4=candidate_poses.unsqueeze(1),     # (N, 1, 4, 4)
            intr4x4=cam_intr4x4.unsqueeze(0).unsqueeze(0),  # (1, 1, 4, 4)
        )  # → (N, V, 2)  pixel coords

        # Depth-check: keep only verts in front of camera
        verts_h = torch.cat([verts, torch.ones(V, 1, device=self.device)], dim=1)  # (V, 4)
        z = torch.einsum("nj,vj->nv", candidate_poses[:, 2, :], verts_h)  # (N, V)
        visible = z > 0  # (N, V)

        # Normalize to [-1, 1] for grid_sample
        grid_x = (verts2d[..., 0] / (img_w - 1)) * 2 - 1  # (N, V)
        grid_y = (verts2d[..., 1] / (img_h - 1)) * 2 - 1  # (N, V)
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(2)  # (N, V, 1, 2)

        # Clamp to image
        valid = (
            visible
            & (grid[..., 0, 0] >= -1) & (grid[..., 0, 0] <= 1)
            & (grid[..., 0, 1] >= -1) & (grid[..., 0, 1] <= 1)
        )  # (N, V)

        # Sample image features at projected positions
        featmap_exp = featmap.unsqueeze(0).expand(N, -1, -1, -1)  # (N, F, H_f, W_f)
        sampled = F.grid_sample(featmap_exp, grid, align_corners=True, mode="bilinear")
        # sampled: (N, F, V, 1) → (N, V, F)
        sampled = sampled.squeeze(-1).permute(0, 2, 1)
        sampled = F.normalize(sampled, dim=-1)

        # Dot product against bank feats
        sim = (sampled * bank.unsqueeze(0)).sum(-1)  # (N, V)
        sim = sim * valid.float()
        denom = valid.float().sum(-1).clamp(min=1)
        scores = sim.sum(-1) / denom  # (N,)
        return scores

    def _refine_pose(
        self,
        featmap: torch.Tensor,
        cam_intr4x4: torch.Tensor,
        img_h: int,
        img_w: int,
        cat_idx: int,
        init_pose: torch.Tensor,
    ) -> torch.Tensor:
        """SE(3) gradient-based refinement of a single pose estimate."""
        from o3b.cv.geometry.transform import (
            proj3d2d_tform4x4_intr4x4_broadcast,
            tform4x4,
        )

        refine_cfg = self.pose_est_refine_cfg
        if not refine_cfg.get("enabled", False):
            return init_pose

        n_iters = int(refine_cfg.get("epochs", 30))
        lr = float(refine_cfg.get("lr", 0.02))
        beta0 = float(refine_cfg.get("beta0", 0.4))
        beta1 = float(refine_cfg.get("beta1", 0.6))

        # detach: refinement only optimises delta, not the feature bank or mesh
        verts = self.meshes.get_verts_with_mesh_id(cat_idx).detach()  # (V, 3)
        bank = F.normalize(self.meshes.get_feats_with_mesh_id(cat_idx).detach(), dim=-1)  # (V, F)
        V = verts.shape[0]

        # Parameterise pose update as a 6D se(3) vector
        delta = nn.Parameter(torch.zeros(6, device=self.device))
        optim = torch.optim.Adam([delta], lr=lr, betas=(beta0, beta1))

        pose = init_pose.detach().clone()

        for _ in range(n_iters):
            optim.zero_grad()

            # Apply delta via se3_exp_map (axis-angle + translation)
            from o3b.cv.geometry.transform import se3_exp_map
            delta_tform = se3_exp_map(delta.unsqueeze(0)).squeeze(0)  # (4, 4)
            cur_pose = tform4x4(delta_tform, pose)  # (4, 4)

            verts2d = proj3d2d_tform4x4_intr4x4_broadcast(
                pts3d=verts.unsqueeze(0),
                tform4x4=cur_pose.unsqueeze(0).unsqueeze(0),
                intr4x4=cam_intr4x4.unsqueeze(0).unsqueeze(0),
            ).squeeze(0)  # (V, 2)

            verts_h = torch.cat([verts, torch.ones(V, 1, device=self.device)], dim=1)
            z = (cur_pose[2, :] @ verts_h.T)  # (V,)

            grid_x = (verts2d[:, 0] / (img_w - 1)) * 2 - 1
            grid_y = (verts2d[:, 1] / (img_h - 1)) * 2 - 1
            valid = (z > 0) & (grid_x >= -1) & (grid_x <= 1) & (grid_y >= -1) & (grid_y <= 1)

            grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).unsqueeze(2)  # (1, V, 1, 2)
            sampled = F.grid_sample(featmap.unsqueeze(0), grid, align_corners=True)
            sampled = sampled.squeeze(0).squeeze(-1).T  # (V, F)
            sampled = F.normalize(sampled, dim=-1)

            sim = (sampled * bank).sum(-1)  # (V,)
            loss = -(sim * valid.float()).sum() / valid.float().sum().clamp(min=1)
            loss.backward()
            optim.step()

        with torch.no_grad():
            delta_tform = se3_exp_map(delta.unsqueeze(0)).squeeze(0)
            return tform4x4(delta_tform, pose).detach()

    def _nn_pnp(
        self,
        featmap: torch.Tensor,
        cam_intr4x4: torch.Tensor,
        img_h: int,
        img_w: int,
        cat_idx: int,
    ) -> torch.Tensor:
        """Dense nearest-neighbour correspondence → EPnP pose.

        Assigns each feature-map pixel to its nearest bank vertex, then
        runs EPnP on the top-K most confident (pxl2d, vert3d) pairs.
        """
        from o3b.cv.geometry.transform import proj3d2d_tform4x4_intr4x4_broadcast
        from o3b.cv.geometry.fit3d2d import batchwise_fit_se3_to_corresp_3d_2d_and_masks

        verts = self.meshes.get_verts_with_mesh_id(cat_idx)  # (V, 3)
        bank = F.normalize(self.meshes.get_feats_with_mesh_id(cat_idx), dim=-1)  # (V, F)
        V = verts.shape[0]
        F_dim = featmap.shape[0]
        H_f, W_f = featmap.shape[1], featmap.shape[2]

        # Sample dense image features
        H, W = img_h, img_w
        ys = torch.linspace(-1, 1, H_f, device=self.device)
        xs = torch.linspace(-1, 1, W_f, device=self.device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        pixel_feats = featmap.permute(1, 2, 0).reshape(-1, F_dim)  # (H_f*W_f, F)
        pixel_feats = F.normalize(pixel_feats, dim=-1)

        # Find NN vertex for each pixel
        sim_mat = pixel_feats @ bank.T  # (H_f*W_f, V)
        nn_vert_idx = sim_mat.argmax(dim=-1)  # (H_f*W_f,)
        nn_verts3d = verts[nn_vert_idx]  # (H_f*W_f, 3)

        # Build pixel 2D positions in original image coords
        px_xs = ((grid_x.reshape(-1) + 1) / 2) * (W - 1)
        px_ys = ((grid_y.reshape(-1) + 1) / 2) * (H - 1)
        pxl2d = torch.stack([px_xs, px_ys], dim=0)  # (2, H_f*W_f)
        pts3d = nn_verts3d.T  # (3, H_f*W_f)

        # Use top-K most confident (highest sim) pixels
        top_k = min(1024, H_f * W_f)
        top_sims = sim_mat.max(dim=-1).values  # (H_f*W_f,)
        topk_idx = top_sims.topk(top_k).indices  # (K,)

        mask = torch.zeros(H_f * W_f, device=self.device, dtype=torch.bool)
        mask[topk_idx] = True

        # batchwise_fit_se3 expects batch dimension; proj_mat must be 2x3 (first 2 rows of K)
        masks_in = mask.unsqueeze(0).unsqueeze(0)           # (1, 1, N)
        pts1 = pts3d.unsqueeze(0)                           # (1, 3, N)
        pxl2 = pxl2d.unsqueeze(0)                          # (1, 2, N)
        proj_mat = cam_intr4x4[:2, :3].unsqueeze(0)        # (1, 2, 3)

        try:
            result = batchwise_fit_se3_to_corresp_3d_2d_and_masks(
                masks_in=masks_in,
                pts1=pts1,
                pxl2=pxl2,
                proj_mat=proj_mat,
                method="cpu-epnp",
            )  # (1, 1, 4, 4)
            return result.squeeze(0).squeeze(0)  # (4, 4)
        except Exception as e:
            logger.warning(f"MorpheusMethod: EPnP failed ({e}), returning identity.")
            return torch.eye(4, device=self.device)

    # ── epnp3d2d: 2D-3D correspondence sampling + render-and-compare ──────
    # NeMo-style inference (od3d.methods.nemo, inference.sample.method=epnp3d2d):
    #   1. dense pixel→vertex correspondence probabilities from feature similarity
    #   2. sample count_cams sets of count_pts (pixel, vertex) pairs, fit one pose
    #      per set via EPnP
    #   3. score every candidate by rendering the feature bank into the image and
    #      comparing against the extracted feature map (render-and-compare)
    #   4. optional gradient refinement of the winner on the same render loss
    #
    # EPnP fits against pixel coordinates, so the candidate poses live in the
    # OpenCV camera convention (+Z forward) — the convention the rasterizer
    # behind get_sim_render expects.  Only the final pose is converted to the
    # OpenGL convention used for pred_cam_tform4x4_obj (see _gl_tform_cv).

    def _gl_tform_cv(self) -> torch.Tensor:
        """(4, 4) OpenCV→OpenGL camera-space flip (negate y and z)."""
        return torch.diag(
            torch.tensor([1.0, -1.0, -1.0, 1.0], device=self.device)
        )

    def _intr_at_featmap_res(
        self, cam_intr4x4: torch.Tensor, img_h: int, img_w: int, feat_h: int, feat_w: int
    ) -> torch.Tensor:
        """Rescale intrinsics from image resolution to feature-map resolution."""
        intr = cam_intr4x4.clone().float()
        intr[0] *= feat_w / img_w
        intr[1] *= feat_h / img_h
        return intr

    def _sample_poses_epnp3d2d(
        self,
        featmap: torch.Tensor,
        intr_ds: torch.Tensor,
        cat_idx: int,
        fo_mask_ds: Optional[torch.Tensor] = None,
        verts_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Sample candidate poses from 2D-3D correspondences via EPnP.

        Args:
            featmap: (F, H_f, W_f) L2-normalised feature map.
            intr_ds: (4, 4) intrinsics at feature-map resolution.
            cat_idx: mesh / category index.
            fo_mask_ds: optional (1, H_f, W_f) object mask restricting the
                pixels correspondences are drawn from.
            verts_override: optional (V, 3) per-instance deformed verts
                (NeMo inst_def6d), same ordering as
                ``get_verts_with_mesh_id(cat_idx)``, to fit EPnP against
                instead of the canonical mesh.  Mirrors
                od3d.methods.nemo.get_samples (epnp3d2d branch): vertex
                *identity* still comes from the canonical feature bank
                (feature similarity doesn't depend on 3D position), only the
                3D fit points themselves are deformed.

        Returns:
            (count_cams, 4, 4) candidate poses, OpenCV convention.
        """
        from o3b.cv.geometry.fit3d2d import batchwise_fit_se3_to_corresp_3d_2d_and_masks

        cfg = self.pose_est_epnp3d2d_cfg
        K = int(cfg.get("count_cams", 100))
        N = int(cfg.get("count_pts", 4))
        top_k = int(cfg.get("pt_nn_top_k", 1))
        use_weights = bool(cfg.get("pt_nn_weights", True))
        T = float(self.train_cfg.get("T", 0.07))

        F_dim, H_f, W_f = featmap.shape
        HW = H_f * W_f

        # dense pixel→vertex similarity, clutter row appended last: (1, V+1, H_f, W_f)
        sim_feats = self.meshes.get_sim_feats2d_img_to_all(
            feats2d_img=featmap[None],
            imgs_sizes=None,
            cams_tform4x4_obj=None,
            cams_intr4x4=None,
            objects_ids=cat_idx,
            add_clutter=True,
            add_other_objects=False,
            dense=True,
            sim_temp=T,
        )

        # per pixel keep only the top-k vertices + clutter; softmax over that
        # support and drop the clutter row → correspondence probabilities
        top_vals, top_ids = sim_feats.sort(dim=1, descending=True)
        sim_sel = torch.full_like(sim_feats, -torch.inf)
        sim_sel = torch.scatter(sim_sel, 1, top_ids[:, :top_k], top_vals[:, :top_k])
        sim_sel[:, -1:] = sim_feats[:, -1:]
        pts3d_prob = torch.softmax(sim_sel, dim=1)[0, :-1].reshape(-1, HW)  # (V, HW)

        if fo_mask_ds is not None:
            pts3d_prob = pts3d_prob * (fo_mask_ds.reshape(1, HW) > 0.5)

        verts = (
            verts_override.detach() if verts_override is not None
            else self.meshes.get_verts_with_mesh_id(cat_idx).detach()
        )  # (V, 3)
        V = verts.shape[0]
        prob_flat = pts3d_prob.reshape(-1)  # (V*HW,)

        # sample K sets of N distinct (vertex, pixel) pairs from the nonzero support
        nz = prob_flat.nonzero(as_tuple=False).squeeze(1)
        prob_nz = prob_flat[nz]
        if nz.numel() < N or not torch.isfinite(prob_nz).all() or prob_nz.sum() <= 0:
            nz = torch.arange(V * HW, device=self.device)
            prob_nz = torch.ones_like(nz, dtype=featmap.dtype)
        pair_ids = nz[
            torch.multinomial(
                prob_nz[None].expand(K, -1), num_samples=N, replacement=False
            )
        ]  # (K, N)
        vert_ids = pair_ids // HW
        pxl_ids = pair_ids % HW

        pts3d = verts[vert_ids].permute(2, 0, 1).reshape(3, -1)  # (3, K*N)
        pxl2d = torch.stack(
            [(pxl_ids % W_f).float(), (pxl_ids // W_f).float()], dim=0
        ).reshape(2, -1)  # (2, K*N) pixel coords at featmap resolution

        # block-diagonal masks: pose k is fit from its own N pairs only
        masks_in = (
            torch.eye(K, device=self.device, dtype=torch.bool)[None, :, :, None]
            .expand(1, K, K, N)
            .reshape(1, K, K * N)
        )
        weights = (
            prob_flat[pair_ids].reshape(1, 1, K * N).expand(1, K, K * N)
            if use_weights else None
        )

        cand = batchwise_fit_se3_to_corresp_3d_2d_and_masks(
            masks_in=masks_in,
            pts1=pts3d[None],
            pxl2=pxl2d[None],
            proj_mat=intr_ds[:2, :3][None],
            method="cpu-epnp",
            weights=weights,
        )[0]  # (K, 4, 4)

        # degenerate fits → identity (NaN/Inf already handled inside the fit)
        bad = (cand.flatten(1).abs() > 1e5).any(dim=1) | (
            cand[:, 3, :3] != 0.0
        ).any(dim=-1)
        cand[bad] = torch.eye(4, device=self.device)
        return cand

    def _score_poses_render(
        self,
        featmap: torch.Tensor,
        intr_ds: torch.Tensor,
        cat_idx: int,
        cand_poses_cv: torch.Tensor,
        feats2d_img_mask: Optional[torch.Tensor] = None,
        depth: Optional[torch.Tensor] = None,
        instance_deform=None,
    ) -> tuple:
        """Render-and-compare: score candidate poses by rendered-feature similarity.

        When ``depth`` is given, a rendered-vs-observed depth term is added to
        the score and the per-candidate median depth ratio is returned as the
        metric scale (NeMo world_scale1d_type='median'): candidate poses from
        EPnP live in mesh/NCDS units, so observed_depth / rendered_depth is the
        NCDS→metric scale of the object.

        Args:
            featmap: (F, H_f, W_f) L2-normalised feature map.
            intr_ds: (4, 4) intrinsics at feature-map resolution.
            cand_poses_cv: (K, 4, 4) candidate poses, OpenCV convention.
            feats2d_img_mask: optional (1, 1, H_f, W_f) mask over image pixels.
            depth: optional (1, 1, H, W) observed metric depth.
            instance_deform: optional OD3D_Meshes_Deform (verts_deform: 1xVx3)
                so rendering/depth-scale recovery uses the per-instance
                deformed mesh, matching od3d.methods.nemo.inference_batch.

        Returns:
            scores: (K,), scales: (K,)
        """
        T = float(self.train_cfg.get("T", 0.07))
        K = cand_poses_cv.shape[0]
        world_scale1d = torch.ones(1, K, device=self.device)
        sim = self.meshes.get_sim_render(
            feats2d_img=featmap[None],
            depth=depth,
            world_scale1d=world_scale1d,
            world_scale1d_type="median" if depth is not None else None,
            cams_tform4x4_obj=cand_poses_cv[None],
            cams_intr4x4=intr_ds[None, None].expand(1, K, 4, 4),
            objects_ids=torch.LongTensor([cat_idx]).to(self.device),
            broadcast_batch_and_cams=True,
            down_sample_rate=1.0,
            feats2d_img_mask=feats2d_img_mask,
            allow_clutter=True,
            add_clutter=True,
            temp=T,
            instance_deform=instance_deform,
        )  # (1, K)
        return sim[0], world_scale1d[0]

    def _refine_pose_render(
        self,
        featmap: torch.Tensor,
        intr_ds: torch.Tensor,
        cat_idx: int,
        init_pose_cv: torch.Tensor,
        feats2d_img_mask: Optional[torch.Tensor] = None,
        instance_deform=None,
    ) -> torch.Tensor:
        """Gradient-based render-and-compare refinement (NeMo inference.refine).

        Optimises an se(3) delta on the render similarity; dims listed in
        refine.dims_detached (transl: 0,1,2 / rot: 3,4,5) are zeroed after each
        step, matching NeMo where by default only the rotation is refined.
        Operates on / returns OpenCV-convention poses.

        Args:
            instance_deform: optional OD3D_Meshes_Deform (verts_deform: 1xVx3)
                — see ``_score_poses_render``.
        """
        from o3b.cv.geometry.transform import se3_exp_map, tform4x4

        refine_cfg = self.pose_est_refine_cfg
        if not refine_cfg.get("enabled", False):
            return init_pose_cv

        n_iters = int(refine_cfg.get("epochs", 30))
        lr = float(refine_cfg.get("lr", 0.02))
        beta0 = float(refine_cfg.get("beta0", 0.4))
        beta1 = float(refine_cfg.get("beta1", 0.6))
        dims_detached = list(refine_cfg.get("dims_detached", [0, 1, 2]))
        transl_scale = float(refine_cfg.get("transl_scale", 0.05))
        update_max = float(refine_cfg.get("update_max", 0.1))
        T = float(self.train_cfg.get("T", 0.07))

        objects_ids = torch.LongTensor([cat_idx]).to(self.device)
        pose = init_pose_cv.detach().clone()
        delta = nn.Parameter(torch.zeros(6, device=self.device))
        optim = torch.optim.Adam([delta], lr=lr, betas=(beta0, beta1))

        try:
            for _ in range(n_iters):
                optim.zero_grad()
                cur = tform4x4(pose, se3_exp_map(delta[None])[0])
                sim = self.meshes.get_sim_render(
                    feats2d_img=featmap[None],
                    cams_tform4x4_obj=cur[None],
                    cams_intr4x4=intr_ds[None],
                    objects_ids=objects_ids,
                    broadcast_batch_and_cams=False,
                    down_sample_rate=1.0,
                    feats2d_img_mask=feats2d_img_mask,
                    allow_clutter=True,
                    add_clutter=True,
                    temp=T,
                    instance_deform=instance_deform,
                )
                # retain_graph: the meshes' cached vertex features carry autograd
                # history shared across iterations; freeing it once would break
                # every following backward.
                (-sim.sum()).backward(retain_graph=True)
                optim.step()

                with torch.no_grad():
                    delta.data[:3] *= transl_scale
                    if dims_detached:
                        delta.data[dims_detached] = 0.0
                    delta.data.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
                    delta.data.clamp_(-update_max, update_max)
                    # rebase so the next iteration optimises a fresh delta
                    pose = tform4x4(pose, se3_exp_map(delta.data[None])[0])
                    delta.data.zero_()
        except Exception as e:
            logger.warning(f"MorpheusMethod: render refine failed ({e}); keeping init pose.")
            return init_pose_cv.detach()

        return pose.detach()

    # ── per-side inference ─────────────────────────────────────────────────

    # ── instance deformation (NeMo inst_def6d) ─────────────────────────────

    def _forward_instance_deform_head(self, backbone_fm, verts, require_grad=False):
        """Run the inst_def6d head: backbone featmap → latent → per-vertex 6D affine.

        Args:
            backbone_fm: (B, Fb, Hf, Wf) backbone feature map.
            verts: (V, 3) canonical verts, in the frame the head expects.
            require_grad: keep the graph (training) or run under no_grad (eval).
        Returns:
            (deformed_verts, latent): ((B, V, 3), (B, L)), or (None, None) when
            no head is configured.
        """
        if self.instance_deform_head is None or verts is None:
            return None, None
        B = backbone_fm.shape[0]
        with torch.set_grad_enabled(require_grad):
            # latent from the backbone featmap via the resnet encoder
            rp = SimpleNamespace(featmap=backbone_fm, feat=None)
            _, rp = self.instance_deform_head.resnet.forward(frames_gt=rp, frames_pred=rp)
            latent = rp.feat  # (B, L)
            verts = verts.to(self.device).float()  # (V, 3)
            cp = SimpleNamespace(
                pts3d=verts[None].expand(B, -1, -1),
                latent=latent, latent_mu=None, latent_logvar=None,
                feat=None, feat_mu=None, feat_logvar=None,
            )
            _, cp = self.instance_deform_head.forward(frames_gt=cp, frames_pred=cp)
            out6d = cp.feat  # (B, V, 6)
            if self.instance_deform_affine:
                deformed = (out6d[..., :3] + 1.0) * verts[None] + out6d[..., 3:]
            else:
                deformed = verts[None] + out6d[..., :3]
        return deformed, latent

    @property
    def _inst_def_active(self) -> bool:
        """Whether the instance-deform head has passed train.epoch_inst_def_start.

        NeMo gates *every* ``get_instance_deform`` call — train_step, test and
        inference_batch — on ``epoch_inst_def_start <= scheduler.last_epoch``
        (od3d.methods.nemo.method). At eval time the analogue of last_epoch is
        the epoch the loaded/just-trained checkpoint reached; checkpoints
        without an epoch (NeMo format) count as fully trained. Without any
        checkpoint the head is at its random init, so it stays off.
        """
        if self.instance_deform_head is None:
            return False
        if self.ckpt_epoch is not None:
            return self.ckpt_epoch >= int(
                self.train_cfg.get("epoch_inst_def_start", 0)
            )
        return self.has_checkpoints

    def _get_instance_deform(self, backbone_fm, objects_ids):
        """Build the ``instance_deform`` the training losses consume.

        Mirrors ``od3d.methods.nemo.method``'s
        ``self.meshes.get_instance_deform(backbone_out, ...)`` in train_step:
        the geometry losses (deform_reg / deform_smooth_reg / deform_latent_reg)
        and the renders are all evaluated on the per-instance deformed mesh.

        Deformation is expressed as an offset w.r.t. the *current* DMTet verts
        (not the checkpoint's obj_morpheus verts, which only exist when a NeMo
        checkpoint was loaded), so this works when training from scratch.

        Returns:
            OD3D_Meshes_Deform with verts_deform (B, V_max, 3) padded per the
            meshes' convention and latent (B, L), or None.
        """
        if self.instance_deform_head is None:
            return None
        from o3b.cv.geometry.objects3d.meshes.meshes import OD3D_Meshes_Deform

        B = backbone_fm.shape[0]
        V_max = self.meshes.verts_counts_max
        verts_deform = torch.zeros(
            (B, V_max, 3), device=self.device, dtype=torch.float32,
        )
        latent = None
        # one head pass per distinct mesh id (a single category in these
        # ablations); verts counts differ per mesh, hence the padded buffer
        for mesh_id in objects_ids.unique():
            sel = (objects_ids == mesh_id).nonzero(as_tuple=True)[0]
            verts = self.meshes.get_verts_with_mesh_id(mesh_id=int(mesh_id))  # (V, 3)
            deformed, latent_sel = self._forward_instance_deform_head(
                backbone_fm[sel], verts, require_grad=True,
            )
            if deformed is None:
                return None
            verts_deform = verts_deform.index_put(
                (sel,), torch.nn.functional.pad(
                    deformed - verts[None], (0, 0, 0, V_max - verts.shape[0]),
                ),
            )
            if latent_sel is not None:
                if latent is None:
                    latent = torch.zeros(
                        (B, latent_sel.shape[-1]), device=self.device,
                        dtype=latent_sel.dtype,
                    )
                latent = latent.index_put((sel,), latent_sel)
        return OD3D_Meshes_Deform(verts_deform=verts_deform, latent=latent)

    def _predict_side(self, batch, prefix: str) -> None:
        """Predict pose and mesh for one side of a pair (or a single frame).

        Args:
            batch: FrameObjectPairBatch or FrameObjectBatch.
            prefix: ``"src_"`` / ``"trgt_"`` for pairs, ``""`` for single frames.
        """
        rgb        = getattr(batch, f"{prefix}rgb",        None)
        cam_intr4x4 = getattr(batch, f"{prefix}cam_intr4x4", None)
        category    = getattr(batch, f"{prefix}category",    None)
        depth       = getattr(batch, f"{prefix}depth",       None)
        fo_mask     = getattr(batch, f"{prefix}fo_mask",     None)
        depth_mask  = getattr(batch, f"{prefix}depth_mask",  None)
        if rgb is None or cam_intr4x4 is None:
            return

        B = rgb.shape[0]
        img_h, img_w = rgb.shape[-2], rgb.shape[-1]

        with torch.set_grad_enabled(False):
            featmap_b, backbone_fm = self._extract_featmaps(rgb.to(self.device))  # (B, F, Hf, Wf), (B, Fb, Hf, Wf)

        # ── instance deformation: per-image 6D affine per vertex (NeMo inst_def6d) ─
        # Gated by train.epoch_inst_def_start like NeMo's inference_batch: an
        # under-trained head must not deform the mesh. With a NeMo checkpoint
        # the head expects verts in the DMTet (obj_morpheus) frame, so the
        # deformed verts are rotated into the canonical GL frame afterwards;
        # natively trained heads already run in the GL frame.
        deformed_verts_gl = None  # (B, V, 3)
        if self._inst_def_active:
            verts_inst_def = self._verts_obj_morpheus
            needs_gl_tform = verts_inst_def is not None
            if verts_inst_def is None:
                verts_inst_def = self.meshes.verts.detach()
            try:
                from o3b.cv.geometry.transform import transf3d_broadcast as _t3d_
                deformed_m, _ = self._forward_instance_deform_head(
                    backbone_fm, verts_inst_def, require_grad=False,
                )
                if deformed_m is not None:
                    if needs_gl_tform and self.obj_gl_tform4x4_obj_morpheus is not None:
                        deformed_verts_gl = _t3d_(
                            deformed_m, self.obj_gl_tform4x4_obj_morpheus.float(),
                        )
                    else:
                        deformed_verts_gl = deformed_m
            except Exception as e:
                logger.warning(f"MorpheusMethod: instance deform failed ({prefix}): {e}")
                deformed_verts_gl = None

        pred_poses = []
        pred_sizes = []

        sample_poses = self._sample_poses() if self.pose_est_method == "sample_uniform" else None

        for b in range(B):
            cat_id = int(category[b]) if category is not None else 0
            cat_name = self.categories[cat_id] if cat_id < len(self.categories) else None
            cat_idx = self.cat_to_idx.get(cat_name, 0) if cat_name else 0

            intr = cam_intr4x4[b].to(self.device)  # (4, 4)
            fm = featmap_b[b]  # (F, H_f, W_f)

            # ── initial pose ─────────────────────────────────────────────
            if self.pose_est_method == "model" and self._pose_model_cfg is not None:
                pose_model = self._get_pose_model()
                def _to_dev(t):
                    return t[b:b+1].to(self.device) if t is not None else None
                frames_gt = SimpleNamespace(
                    rgb=rgb[b:b+1].to(self.device),
                    cam_intr4x4=intr.unsqueeze(0),
                    depth=_to_dev(depth),
                    fo_mask=_to_dev(fo_mask),
                    depth_mask=_to_dev(depth_mask),
                )
                with torch.no_grad():
                    _, frames_pred = pose_model.forward(
                        frames_gt=frames_gt, frames_pred=None
                    )
                init_pose = frames_pred.cam_tform4x4_obj_ncds[0]  # (4, 4)
            elif self.pose_est_method == "model":
                # no model configured → use GT pose directly, skip all post-processing
                gt_poses = getattr(batch, f"{prefix}cam_tform4x4_obj_ncds", None)
                oracle_pose = gt_poses[b].to(self.device).detach() if gt_poses is not None else torch.eye(4, device=self.device)
                pred_poses.append(oracle_pose)
                # obj_size3d must be a (3,) per-axis extent (used by the bbox builder),
                # so use the mesh range like the sampling paths — not cam_bbox3d (8,3).
                pred_sizes.append(self.meshes.get_ranges()[cat_idx].to(self.device))
                continue
            elif self.pose_est_method == "epnp3d2d":
                # 2D-3D correspondence sampling + render-and-compare (NeMo style).
                # Everything runs in the OpenCV convention the EPnP fit and the
                # rasterizer use; only the winner is converted to OpenGL.
                H_f, W_f = fm.shape[-2], fm.shape[-1]
                intr_ds = self._intr_at_featmap_res(intr, img_h, img_w, H_f, W_f)
                mask_ds = None
                if fo_mask is not None and bool(
                    self.pose_est_epnp3d2d_cfg.get("use_mask_object", False)
                ):
                    m = fo_mask[b:b+1].to(self.device).float()  # (1, 1|C, H, W)
                    if m.dim() == 3:
                        m = m[:, None]
                    mask_ds = F.interpolate(m[:, :1], size=(H_f, W_f), mode="nearest")[0]
                depth_b = None
                if depth is not None and bool(
                    self.pose_est_epnp3d2d_cfg.get("scale_from_depth", True)
                ):
                    depth_b = depth[b:b+1].to(self.device).float()  # (1, 1|C, H, W)
                    if depth_b.dim() == 3:
                        depth_b = depth_b[:, None]
                    depth_b = depth_b[:, :1]

                # per-instance deformed mesh (NeMo inst_def6d): the canonical
                # mesh only stands in for whichever instance is in this frame,
                # so EPnP fit points / render-and-compare scoring / refinement
                # should all use the deformed shape — mirrors od3d.methods.nemo
                # (get_samples' epnp3d2d pts3d, inference_batch's get_sim_render
                # calls), which thread `instance_deform` through every one of
                # these.  Previously this repo only used it for the viz mesh.
                canonical_verts = self.meshes.get_verts_with_mesh_id(cat_idx)
                verts_override_b = None
                instance_deform_b = None
                if deformed_verts_gl is not None:
                    acc = getattr(self.meshes, "verts_counts_acc_from_0", None)
                    v0 = acc[cat_idx] if acc is not None else 0
                    v1 = acc[cat_idx + 1] if acc is not None else deformed_verts_gl.shape[1]
                    verts_override_b = deformed_verts_gl[b, v0:v1].float()
                    deform_offset_b = (verts_override_b - canonical_verts.float()).detach()
                    from o3b.cv.geometry.objects3d.meshes.meshes import OD3D_Meshes_Deform
                    instance_deform_b = OD3D_Meshes_Deform(verts_deform=deform_offset_b[None])

                with torch.no_grad():
                    cand_cv = self._sample_poses_epnp3d2d(
                        fm, intr_ds, cat_idx, mask_ds, verts_override=verts_override_b,
                    )
                    scores, scales = self._score_poses_render(
                        fm, intr_ds, cat_idx, cand_cv,
                        feats2d_img_mask=mask_ds[None] if mask_ds is not None else None,
                        depth=depth_b,
                        instance_deform=instance_deform_b,
                    )
                    best = scores.argmax()
                    init_pose_cv = cand_cv[best]
                    # NCDS→metric scale from observed vs rendered depth
                    scale1d = scales[best].clamp(min=1e-6)
                with torch.enable_grad():
                    final_pose_cv = self._refine_pose_render(
                        fm, intr_ds, cat_idx, init_pose_cv,
                        feats2d_img_mask=mask_ds[None] if mask_ds is not None else None,
                        instance_deform=instance_deform_b,
                    )
                # match the GT cam_tform4x4_obj_ncds format: metric scale embedded
                # in the linear part and translation (rows 0-2), OpenGL convention
                final_pose = self._gl_tform_cv() @ final_pose_cv
                final_pose[:3] = final_pose[:3] * scale1d
                pred_poses.append(final_pose.detach())
                # size from the deformed mesh's own extent where available, so it
                # reflects this instance's proportions rather than the canonical mean
                if verts_override_b is not None:
                    obj_range = verts_override_b.max(dim=0).values - verts_override_b.min(dim=0).values
                else:
                    obj_range = self.meshes.get_ranges()[cat_idx].to(self.device)
                pred_sizes.append((obj_range * scale1d).detach())
                continue
            elif self.pose_est_method == "sample_nn_pnp":
                # dense NN correspondences → EPnP as the initial pose estimator
                with torch.no_grad():
                    init_pose = self._nn_pnp(fm, intr, img_h, img_w, cat_idx)
            else:
                # sample_uniform: spherical sampling
                with torch.no_grad():
                    scores = self._score_poses(
                        fm, intr, img_h, img_w, cat_idx, sample_poses
                    )
                init_pose = sample_poses[scores.argmax()]  # (4, 4)

            # ── SE(3) refinement (gated by refine.enabled) ───────────────
            with torch.enable_grad():
                final_pose = self._refine_pose(
                    fm, intr, img_h, img_w, cat_idx, init_pose
                )

            pred_poses.append(final_pose)
            pred_sizes.append(self.meshes.get_ranges()[cat_idx].to(self.device))  # (3,)

        batch_device = rgb.device
        pred_cam_tform4x4_obj = torch.stack(pred_poses, dim=0).detach().to(batch_device)   # (B, 4, 4)
        pred_obj_size3d = torch.stack(pred_sizes, dim=0).detach().to(batch_device)         # (B, 3)

        setattr(batch, f"{prefix}pred_cam_tform4x4_obj", pred_cam_tform4x4_obj)
        setattr(batch, f"{prefix}pred_obj_size3d", pred_obj_size3d)
        # L2-normalised feature maps for downstream featmap-correspondence eval/viz
        setattr(batch, f"{prefix}featmap", featmap_b.detach().cpu())

        # Write per-sample mesh list for downstream tasks
        if category is not None:
            meshes_list = [
                self.meshes.get_meshes_with_ids([self.cat_to_idx.get(
                    self.categories[int(category[b])], 0
                )])
                for b in range(B)
            ]
            setattr(batch, f"{prefix}meshes", meshes_list)

        # Predicted mesh per sample, for camera-space 3-D viz.  Verts are already in
        # the canonical GL object frame: obj_gl_tform4x4_obj_morpheus is applied to
        # self.meshes.verts right after checkpoint loading / update_verts in
        # _load_checkpoints, so no per-sample rotation is needed here.  When the
        # instance deformation head is active, each sample gets its own deformed
        # verts (computed above from the image, then rotated to obj_gl).
        # Verts stay in normalised (ncds) space: pred_cam_tform4x4_obj is the NCDS
        # pose (cam ← obj_ncds), so it maps normalised verts straight to camera
        # space.  (If the pose is ever switched to metric, scale verts here by
        # max(size3d) / _OBJ_SIZE_NCDS to match.)  Deformation leaves the verts
        # only nominally NCDS, so mesh_ncds_rescale / mesh_ncds_recenter put them
        # back on the convention the pose assumes.
        try:
            from o3b.data.datatypes.mesh import Mesh as _Mesh, verts_ncds as _verts_ncds
            pred_mesh_list = []
            for b in range(B):
                cat_id  = int(category[b]) if category is not None else 0
                cat_nm  = self.categories[cat_id] if cat_id < len(self.categories) else None
                cat_idx = self.cat_to_idx.get(cat_nm, 0) if cat_nm else 0
                if deformed_verts_gl is not None:
                    # deformed verts are packed like self.meshes.verts → slice per mesh
                    acc = getattr(self.meshes, "verts_counts_acc_from_0", None)
                    v0 = acc[cat_idx] if acc is not None else 0
                    v1 = acc[cat_idx + 1] if acc is not None else deformed_verts_gl.shape[1]
                    verts = deformed_verts_gl[b, v0:v1].float().detach().cpu()        # (V,3) obj_gl (ncds), deformed
                else:
                    verts = self.meshes.get_verts_with_mesh_id(cat_idx).float().detach().cpu()  # (V,3) obj_gl (ncds)
                faces = self.meshes.get_faces_with_mesh_id(cat_idx).long().detach().cpu()   # (F,3)
                verts = _verts_ncds(verts, self.mesh_ncds_rescale, self.mesh_ncds_recenter)
                pred_mesh_list.append(_Mesh(verts=verts, faces=faces))
            setattr(batch, f"{prefix}pred_mesh", pred_mesh_list)
        except Exception as e:
            logger.warning(f"MorpheusMethod: pred_mesh build failed ({prefix}): {e}")

    # ── qualitative: render sampled poses ─────────────────────────────────

    def _render_pose_qualit(
        self,
        rgb: torch.Tensor,
        cam_intr4x4: torch.Tensor,
        cat_idx: int,
        sample_poses: torch.Tensor,
        scores: torch.Tensor,
        top_k: int = 6,
    ) -> torch.Tensor:
        """Project mesh verts for top-K scored poses onto the RGB image.

        Returns a (3, H, W*(top_k+1)) composite: original RGB followed by
        top_k pose hypotheses side-by-side, each with projected verts drawn
        as coloured dots.
        """
        from o3b.cv.geometry.transform import proj3d2d_tform4x4_intr4x4_broadcast

        H, W = rgb.shape[-2], rgb.shape[-1]
        verts = self.meshes.get_verts_with_mesh_id(cat_idx)  # (V, 3)
        V = verts.shape[0]

        k = min(top_k, sample_poses.shape[0])
        top_idx = scores.topk(k).indices  # (k,)
        top_poses = sample_poses[top_idx]  # (k, 4, 4)

        # Project verts for all top poses: (k, V, 2)
        verts2d = proj3d2d_tform4x4_intr4x4_broadcast(
            pts3d=verts.unsqueeze(0),
            tform4x4=top_poses.unsqueeze(1),
            intr4x4=cam_intr4x4.unsqueeze(0).unsqueeze(0),
        )  # (k, V, 2)

        verts_h = torch.cat([verts, torch.ones(V, 1, device=self.device)], dim=1)
        z = torch.einsum("pj,vj->pv", top_poses[:, 2, :], verts_h)  # (k, V)

        frames = [rgb.float().clamp(0, 1)]  # start with original RGB

        radius = max(2, H // 100)

        for p in range(k):
            frame = rgb.float().clamp(0, 1).clone()  # (3, H, W)
            # colour ramp: rank 0 = green, rank k-1 = red
            t = p / max(k - 1, 1)
            colour = torch.tensor([t, 1.0 - t, 0.0], device=self.device)

            for v in range(V):
                if z[p, v] <= 0:
                    continue
                px = int(verts2d[p, v, 0].item())
                py = int(verts2d[p, v, 1].item())
                if not (radius <= px < W - radius and radius <= py < H - radius):
                    continue
                frame[:, py - radius:py + radius, px - radius:px + radius] = colour.unsqueeze(-1).unsqueeze(-1)

            frames.append(frame)

        return torch.cat(frames, dim=-1)  # (3, H, W*(k+1))

    # ── qualitative: mesh overlay ─────────────────────────────────────────

    def _render_mesh_overlay(
        self,
        rgb: torch.Tensor,
        cam_intr4x4: torch.Tensor,
        cat_idx: int,
        cam_tform4x4_obj: torch.Tensor,
        alpha: float = 0.5,
    ) -> torch.Tensor:
        """Render the predicted mesh and blend it over RGB.

        Returns (3, H, W) float [0, 1].
        """
        from o3b.cv.geometry.objects3d.objects3d import PROJECT_MODALITIES

        H, W = int(rgb.shape[-2]), int(rgb.shape[-1])
        # cam_tform4x4_obj is stored in the OpenGL convention; render_batch(opengl=True)
        # converts it to the OpenCV convention its rasterizer expects.
        try:
            with torch.no_grad():
                mods2d = self.meshes.render_batch(
                    cams_tform4x4_obj=cam_tform4x4_obj.to(self.device)[None],
                    cams_intr4x4=cam_intr4x4.to(self.device)[None],
                    imgs_sizes=torch.tensor([H, W], device=self.device),
                    objects_ids=torch.tensor([cat_idx], device=self.device),
                    modalities=[PROJECT_MODALITIES.MASK],
                    opengl=True,
                )
        except Exception as e:
            logger.warning(f"MorpheusMethod: mesh render failed: {e}")
            return rgb

        mask = mods2d[PROJECT_MODALITIES.MASK][0, 0]  # (H', W')
        if mask.shape != (H, W):
            mask = F.interpolate(
                mask[None, None], size=(H, W), mode="bilinear", align_corners=False
            )[0, 0]

        mask = mask.to(rgb.device)
        tint = torch.tensor([0.0, 0.8, 0.4], device=rgb.device, dtype=rgb.dtype).view(3, 1, 1)
        overlay = rgb * (1 - mask * alpha) + tint * (mask * alpha)
        return overlay.clamp(0, 1)

    # ── qualitative: FrameObject viz ──────────────────────────────────────

    # ── qualitative: PCA feature map ──────────────────────────────────────

    def _render_featmap_pca(
        self,
        src_featmap: torch.Tensor,
        trgt_featmap: torch.Tensor,
    ) -> torch.Tensor:
        """PCA-compress src+trgt feature maps jointly to 3 channels for RGB viz.

        PCA is fit on combined src+trgt pixels so colour is comparable across
        both views.  Returns (3, H, 2W) side-by-side uint8 image in [0, 1].

        Args:
            src_featmap:  (F, H, W) — already L2-normalised.
            trgt_featmap: (F, H, W) — already L2-normalised.
        """
        F_dim, H, W = src_featmap.shape

        # Flatten spatial dims: (N, F) for N = 2*H*W pixels
        src_flat  = src_featmap.reshape(F_dim, -1).T   # (H*W, F)
        trgt_flat = trgt_featmap.reshape(F_dim, -1).T  # (H*W, F)
        combined  = torch.cat([src_flat, trgt_flat], dim=0)  # (2*H*W, F)

        # PCA via truncated SVD — fit jointly on both views
        with torch.no_grad():
            _, _, Vt = torch.pca_lowrank(combined, q=3, center=True)
            proj = combined @ Vt  # (2*H*W, 3)

        # Normalize to [0, 1]
        lo  = proj.min(dim=0).values
        hi  = proj.max(dim=0).values
        proj = (proj - lo) / (hi - lo + 1e-6)

        src_pca  = proj[:H * W].T.reshape(3, H, W)   # (3, H, W)
        trgt_pca = proj[H * W:].T.reshape(3, H, W)   # (3, H, W)

        return torch.cat([src_pca, trgt_pca], dim=-1)  # (3, H, 2W)

    # ── forward ────────────────────────────────────────────────────────────

    def forward(self, batch, return_qualit: bool = False):
        is_pair = any(getattr(batch, f"src_{inp}", None) is not None for inp in _FRAME_INPUTS)
        if is_pair:
            self._predict_side(batch, "src_")
            self._predict_side(batch, "trgt_")
        else:
            self._predict_side(batch, "")

        if not return_qualit:
            return batch

        qualit_dict = {}

        # ── PCA feature map (always available) ───────────────────────────
        src_rgb = getattr(batch, "src_rgb" if is_pair else "rgb", None)
        trgt_rgb = getattr(batch, "trgt_rgb", src_rgb)  # fallback to src for single frame
        if src_rgb is not None:
            with torch.no_grad():
                src_fm  = self._extract_featmap(src_rgb[:1].to(self.device))[0]   # (F, H, W)
                trgt_fm = self._extract_featmap(trgt_rgb[:1].to(self.device))[0]  # (F, H, W)
                pca_img = self._render_featmap_pca(src_fm, trgt_fm)  # (3, H, 2W)
            qualit_dict["qualit/morpheus_featmap_pca"] = (
                pca_img.permute(1, 2, 0).cpu().float().numpy()
            )

        # ── mesh overlay on src RGB ───────────────────────────────────────
        cam_intr4x4_q = getattr(batch, "src_cam_intr4x4" if is_pair else "cam_intr4x4", None)
        category_q    = getattr(batch, "src_category" if is_pair else "category", None)
        pred_pose_key = "src_pred_cam_tform4x4_obj" if is_pair else "pred_cam_tform4x4_obj"
        pred_pose_q   = getattr(batch, pred_pose_key, None)
        if src_rgb is not None and cam_intr4x4_q is not None and pred_pose_q is not None:
            b = 0
            cat_id_q   = int(category_q[b]) if category_q is not None else 0
            cat_name_q = self.categories[cat_id_q] if cat_id_q < len(self.categories) else None
            cat_idx_q  = self.cat_to_idx.get(cat_name_q, 0) if cat_name_q else 0
            overlay = self._render_mesh_overlay(
                rgb=src_rgb[b].to(self.device),
                cam_intr4x4=cam_intr4x4_q[b],
                cat_idx=cat_idx_q,
                cam_tform4x4_obj=pred_pose_q[b],
            )
            qualit_dict["qualit/morpheus_mesh_overlay"] = (
                overlay.permute(1, 2, 0).cpu().float().numpy()
            )

        # ── pose render (sample_uniform: top-K hypotheses; sample_nn_pnp: predicted pose) ─
        if self.pose_est_method in ("sample_uniform", "sample_nn_pnp") and src_rgb is not None:
            cam_intr4x4 = getattr(batch, "src_cam_intr4x4" if is_pair else "cam_intr4x4", None)
            category    = getattr(batch, "src_category" if is_pair else "category", None)
            if cam_intr4x4 is not None:
                b = 0
                cat_id   = int(category[b]) if category is not None else 0
                cat_name = self.categories[cat_id] if cat_id < len(self.categories) else None
                cat_idx  = self.cat_to_idx.get(cat_name, 0) if cat_name else 0
                img_h, img_w = src_rgb.shape[-2], src_rgb.shape[-1]

                if self.pose_est_method == "sample_uniform":
                    sample_poses = self._sample_poses()
                    with torch.no_grad():
                        scores = self._score_poses(
                            self._extract_featmap(src_rgb[:1].to(self.device))[0],
                            cam_intr4x4[b].to(self.device),
                            img_h, img_w, cat_idx, sample_poses,
                        )
                else:
                    # sample_nn_pnp: render the single predicted pose
                    pred_key = "src_pred_cam_tform4x4_obj" if is_pair else "pred_cam_tform4x4_obj"
                    pred_pose = getattr(batch, pred_key, None)
                    if pred_pose is None:
                        pred_pose = torch.eye(4).unsqueeze(0)
                    sample_poses = pred_pose[b:b+1].to(self.device)  # (1, 4, 4)
                    scores = torch.ones(1, device=self.device)

                composite = self._render_pose_qualit(
                    src_rgb[b].to(self.device), cam_intr4x4[b].to(self.device),
                    cat_idx, sample_poses, scores,
                )
                qualit_dict["qualit/morpheus_sampled_poses"] = (
                    composite.permute(1, 2, 0).cpu().float().numpy()
                )

        # ── FrameObject viz with predicted pose ──────────────────────────
        b = 0
        sides = [("src_", "src"), ("trgt_", "trgt")] if is_pair else [("", "")]
        for prefix, side_name in sides:
            rgb_field = f"{prefix}rgb" if prefix else "rgb"
            if getattr(batch, rgb_field, None) is None:
                continue
            try:
                from o3b.data.datatypes.frame_object import get_frame_object_from_batch
                fo = get_frame_object_from_batch(batch, b, prefix=prefix)
                key_base = f"qualit/morpheus_fo_{side_name}" if side_name else "qualit/morpheus_fo"
                fo_img = fo.viz(show=False)
                if fo_img is not None:
                    qualit_dict[key_base] = fo_img.permute(1, 2, 0).cpu().float().numpy()
                fo_3d = fo.viz3d()
                if fo_3d is not None:
                    qualit_dict[f"{key_base}_3d"] = fo_3d
            except Exception as e:
                logger.warning(f"MorpheusMethod: FrameObject viz failed ({prefix}b{b}): {e}", exc_info=True)

        return (batch, qualit_dict) if qualit_dict else batch

    # ── training ───────────────────────────────────────────────────────────

    def train_method(self, dataset=None):
        """Train backbone head + mesh feat bank using GT poses.

        Args:
            dataset: Optional dataset override; if None, the dataset is
                     created lazily from ``train.dataset_train`` (see
                     ``_get_dataset_train``).
        """
        from torch.utils.data import DataLoader

        # ── distributed data parallel (torchrun) ─────────────────────────────
        # All no-ops with WORLD_SIZE unset. dataloader.batch_size is the
        # *per-rank* batch size, so the effective batch grows with the number
        # of GPUs (ablation/morpheus/batch_size/n<N>g<G>bs<B>.yaml).
        from o3b import ddp
        from torch.utils.data.distributed import DistributedSampler

        rank, world_size = ddp.get_rank(), ddp.get_world_size()
        is_main = ddp.is_main_process(rank)
        distributed = ddp.is_initialized()

        if dataset is None:
            # rank 0 goes first: a cold sharded cache is *built* by the first
            # process that opens it, and several ranks writing the same Arrow
            # shards would corrupt them. The others wait here and then find it
            # warm. Each rank still holds its own dataset object — only the
            # build is serialised.
            if distributed and not is_main:
                ddp.dist_sync_processes()
            dataset = self._get_dataset_train()
            if distributed and is_main:
                ddp.dist_sync_processes()
            if dataset is None:
                logger.warning("MorpheusMethod.train: no train.dataset_train config.")
                return

        train_cfg = self.train_cfg
        epochs = int(train_cfg.get("epochs", 40))
        # NeMo schedule (od3d.methods.nemo.method), all compared against the
        # 0-based epoch (there = self.scheduler.last_epoch):
        #   epoch_app_start                    appearance loss starts
        #   epoch_inst_def_start               instance deform starts
        #   epoch_cat_verts_requires_grad_stop category geometry (DMTet SDF)
        #                                      stops receiving gradients
        epoch_app_start = int(train_cfg.get("epoch_app_start", 0))
        epoch_inst_def_start = int(train_cfg.get("epoch_inst_def_start", 0))
        epoch_cat_verts_stop = int(
            train_cfg.get("epoch_cat_verts_requires_grad_stop", 9999999)
        )
        # gradient accumulation (od3d.methods.nemo.method's
        # train.batch_accumulate_to_next_step): backpropagate every batch but
        # only step the optimizer every N of them, so the optimizer sees an
        # N times larger batch at one batch's worth of activation memory.
        # Each batch's loss is divided by N so the accumulated gradient is the
        # mean over the N batches, i.e. the same update a single batch of
        # N * dataloader.batch_size would produce.
        batch_accumulate = max(1, int(
            train_cfg.get("batch_accumulate_to_next_step", 1),
        ))

        dl_cfg = train_cfg.get("dataloader", {})
        from o3b.data.datatypes.frame_object import collate_frame_objects
        collate_fn = getattr(dataset, "collate_fn", collate_frame_objects)
        # each rank draws a disjoint, per-epoch reshuffled slice of the dataset
        sampler = (DistributedSampler(dataset, num_replicas=world_size,
                                      rank=rank, shuffle=True)
                   if distributed else None)
        num_workers = int(dl_cfg.get("num_workers", 4))
        # Keeping the workers alive across epochs skips re-forking them and
        # re-opening the sharded Arrow dataset at every epoch boundary. That
        # start-up shows up as the epoch's first-batch stall, and it is a
        # *fixed* per-epoch cost: harmless at 125 steps/epoch (~4% of the
        # single-GPU epoch here), but it does not shrink under DDP, where each
        # rank's epoch is world_size times shorter — at 4 GPUs the same stall
        # is ~16% of the epoch and eats a sixth of the expected speed-up.
        # The cost is that the workers hold their shared-memory tensors and
        # fds for the whole run rather than releasing them each epoch, which
        # is why this is opt-in (see o3b.dataloading on the fd limit).
        # torch rejects persistent_workers without workers to persist.
        persistent_workers = bool(dl_cfg.get("persistent_workers", False)) and num_workers > 0
        loader = DataLoader(
            dataset,
            batch_size=int(dl_cfg.get("batch_size", 8)),
            num_workers=num_workers,
            # default off: the pin-memory thread is an extra hop that holds
            # another batch's worth of shared tensors alive, and it is the
            # thread that dies first when fds run short (see
            # o3b.dataloading).  Gain is small here — the model
            # step dominates — so opt in per config, not by default.
            pin_memory=bool(dl_cfg.get("pin_memory", False)),
            collate_fn=collate_fn,
            sampler=sampler,
            shuffle=sampler is None,
            persistent_workers=persistent_workers,
        )

        # ── optimizer + lr schedule ──────────────────────────────────────────
        # train.optimizer / train.scheduler follow od3d's contract
        # (od3d/config/methods/optimizer/*.yaml): a dotted `class_name` plus
        # `kwargs`, instantiated through o3b.io.get_obj_from_config, which
        # drops the kwargs the class does not take — so one optimizer config
        # can be shared by optimizers with different signatures.
        # Two keys sit next to `kwargs` rather than inside it:
        #   warmup — optimizer *steps* over which the lr ramps linearly from
        #            lr/warmup up to lr (genpose2's schedule). Counted in
        #            steps, not batches, so batch_accumulate_to_next_step does
        #            not stretch the ramp. Skipped when resuming (start_epoch
        #            > 0), matching od3d's `scheduler.last_epoch > 0` guard.
        #   lr_min — floor the scheduler decay may not fall below.
        from omegaconf import ListConfig
        from omegaconf import OmegaConf as _OC
        from o3b.io import get_obj_from_config

        def _as_number(value):
            """Parse config numbers that arrived as strings.

            The bench CLI reads these configs with yaml.safe_load, whose
            YAML-1.1 resolver only treats an exponent form as a float when it
            carries a dot: `lr: 1e-3` loads as the *string* "1e-3" and reaches
            torch.optim.Adam as one ("'<=' not supported between instances of
            'float' and 'str'"). Coerce what looks numeric, recursing into
            lists (betas) and leaving genuine strings alone.
            """
            if isinstance(value, str):
                try:
                    return float(value)
                except ValueError:
                    return value
            if isinstance(value, (list, ListConfig)):
                return [_as_number(v) for v in value]
            return value

        optim_cfg = _OC.create(dict(train_cfg.get("optimizer", {}) or {}))
        if not optim_cfg.get("class_name"):
            optim_cfg.class_name = "torch.optim.Adam"
        if not optim_cfg.get("kwargs"):
            optim_cfg.kwargs = {"lr": 1e-4, "weight_decay": 1e-4}
        optim_cfg.kwargs = {k: _as_number(v) for k, v in optim_cfg.kwargs.items()}
        params = list(self.meshes.parameters())
        params += [p for p in self.model.parameters() if p.requires_grad]
        # the inst_def6d head is built at eval() on the method (not inside
        # self.meshes), so its parameters have to be collected explicitly —
        # otherwise deform_reg / deform_smooth_reg have nothing to act on
        if self.instance_deform_head is not None:
            params += [p for p in self.instance_deform_head.parameters()
                       if p.requires_grad]
        # torch seeds its generator from OS entropy, so the ranks' freshly
        # initialised heads differ; start them all from rank 0's weights.
        # `params` is built from identically configured modules in the same
        # order everywhere, which is what average_gradients relies on.
        if distributed:
            ddp.broadcast_module_states(
                [self.model, self.meshes, self.instance_deform_head],
            )
        optimizer = get_obj_from_config(params, config=optim_cfg)
        lr_min = float(optim_cfg.get("lr_min") or 0.0)
        # the lr each param group is configured with — the warmup ramps up to
        # it, and the scheduler decays from it
        base_lrs = [group["lr"] for group in optimizer.param_groups]
        # both assigned once start_epoch is known (below), read at call time
        scheduler = None
        warmup_steps = 0
        warmup_steps_done = 0

        def _optim_step():
            """Apply the accumulated gradients and open the next window.

            A no-op while nothing has been backpropagated (the whole window
            fell before epoch_app_start, say): stepping there would only let
            Adam's momentum keep moving on stale gradients.
            """
            nonlocal accum_pending
            if accum_pending == 0:
                return
            if distributed:
                # replaces DDP's gradient hooks: mean over ranks, in place,
                # so optimizer.step() applies the same update everywhere and
                # the replicas stay identical
                ddp.average_gradients(params)
            optimizer.step()
            optimizer.zero_grad()
            accum_pending = 0
            _warmup_step()

        def _warmup_step():
            """Advance the linear lr ramp by one optimizer step.

            Writes lr = base_lr * (step / warmup) directly, and stops once the
            ramp is full: from there the epoch scheduler owns the lr, and a
            warmup still rewriting it from base_lr would undo every decay.
            A ramp long enough to outlive its epoch does exactly that to the
            epochs it spans — keep `warmup` well under one epoch's worth of
            optimizer steps (len(loader) / batch_accumulate_to_next_step).
            """
            nonlocal warmup_steps_done
            if warmup_steps_done >= warmup_steps:
                return
            warmup_steps_done += 1
            factor = warmup_steps_done / warmup_steps
            for group, base_lr in zip(optimizer.param_groups, base_lrs):
                group["lr"] = base_lr * factor
            _clamp_lr()

        def _clamp_lr():
            """Hold the lr at train.optimizer.lr_min (no-op when unset)."""
            if lr_min <= 0.0:
                return
            for group in optimizer.param_groups:
                if group["lr"] < lr_min:
                    group["lr"] = lr_min

        # referenced by _optim_step before the epoch loop assigns them
        accum_pending = 0
        accum_batches = 0

        # ── loss tasks: appearance (CamApp2D3D) + 2D geometry (CamGeo2D3D)
        #    + object-space regularizers (ObjGeo3D) ────────────────────────────
        # Built from train.loss.<name>.class_name via the o3b task registry,
        # ported from od3d.methods.nemo.method.py's train.loss.appear/geo
        # branches (see the task docstrings for what's ported vs. inert).
        # Each task returns (loss, metrics); loss is already weighted.
        from o3b.task.task import build_task
        loss_cfg = train_cfg.get("loss", {}) or {}

        def _build_loss_task(name):
            cfg = loss_cfg.get(name) or {}
            if not cfg.get("class_name"):
                return None
            task = build_task(_OC.create(dict(cfg)))
            is_active = getattr(task, "is_active", None)
            if callable(is_active) and not is_active():
                return None
            return task

        task_appear = _build_loss_task("appear")
        task_geo = _build_loss_task("geo")
        # object-space regularizers (sdf / smooth / deform); no camera or image
        task_obj_geo = _build_loss_task("obj_geo")

        # instance deformation is only worth computing when something consumes
        # it: the deform regularizers, or the renders/features it deforms.
        # Gated by train.epoch_inst_def_start like NeMo's train_step.
        use_inst_def = self.instance_deform_head is not None and (
            task_geo is not None or task_appear is not None
            or task_obj_geo is not None
        )

        # ── wandb (optional): per-batch loss reporting ───────────────────────
        _wb = None
        try:
            import wandb as _wb_mod
            if _wb_mod.run is not None:
                _wb = _wb_mod
        except ImportError:
            pass

        # qualitative logging: the first N batches of every epoch also render
        # their loss-task images (CamGeo2D3D: rendered vs. GT mask)
        qualit_log_batches = int(train_cfg.get("qualit_log_batches", 1))

        ckpt_dir = train_cfg.get("checkpoint_dir")

        # resume from the loaded checkpoint's epoch (0 without a checkpoint)
        start_epoch = int(self.ckpt_epoch or 0)
        if start_epoch >= epochs:
            logger.info(f"MorpheusMethod.train: checkpoint epoch {start_epoch} "
                        f">= epochs {epochs}, nothing to train.")
            return
        if start_epoch > 0:
            logger.info(f"MorpheusMethod.train: resuming at epoch {start_epoch}/{epochs}")

        # out of the inference mode __init__ left every sub-module in, and drop
        # the renderings cached for the geometry this run is about to change
        # (NeMo train_epoch).  _set_eval_mode() at the end puts them back.
        self._set_train_mode()

        # ── lr schedule, now that the resume epoch is known ───────────────────
        # train.scheduler is stepped once per epoch (NeMo's schedule), so its
        # last_epoch tracks the training epoch. The checkpoints carry no
        # optimizer/scheduler state, so a resumed run replays the decay from
        # scratch to land on the lr the epoch it resumes at would have had.
        sched_cfg = _OC.create(dict(train_cfg.get("scheduler", {}) or {}))
        if sched_cfg.get("kwargs"):
            sched_cfg.kwargs = {k: _as_number(v) for k, v in sched_cfg.kwargs.items()}
        if sched_cfg.get("class_name"):
            scheduler = get_obj_from_config(optimizer, config=sched_cfg)
            if start_epoch > 0:
                import warnings
                with warnings.catch_warnings():
                    # torch warns about every step() taken before the first
                    # optimizer.step(); here that is the replay, not a bug
                    warnings.simplefilter("ignore", UserWarning)
                    for _ in range(start_epoch):
                        scheduler.step()
                _clamp_lr()
                logger.info(
                    f"MorpheusMethod.train: lr at epoch {start_epoch} is "
                    f"{optimizer.param_groups[0]['lr']:.2e}",
                )
        # the ramp is a start-of-training transient: a resumed run is already
        # past it (od3d skips it on scheduler.last_epoch > 0). `warmup` may
        # also live under train.scheduler as od3d's n_warmup_steps.
        if start_epoch == 0:
            warmup_steps = int(
                optim_cfg.get("warmup") or sched_cfg.get("n_warmup_steps") or 0,
            )
            if warmup_steps > 0:
                # start at step 0's lr rather than the full base lr, which the
                # first batches would otherwise see before the first ramp step
                _warmup_step()
                logger.info(
                    f"MorpheusMethod.train: lr warmup over {warmup_steps} "
                    f"optimizer steps up to {base_lrs[0]:.2e}",
                )

        # ── cost metrics ─────────────────────────────────────────────────────
        # Mirrors the eval-side keys in o3b.run:
        #   time_step_s_per_sample                    fwd + bwd + optimizer only
        #   time_step_s_per_sample_with_data_loading  … plus the dataloader wait
        #     preceding each step, i.e. the full iteration wall time.  The gap
        #     between the two is what the input pipeline costs: if it is large,
        #     raise dl.num_workers rather than optimising the model step.
        #   time_total_s                              the whole training call
        #   gpu_mem_peak_gb            peak *allocated* by the torch allocator
        #   gpu_mem_peak_reserved_gb   peak *reserved* from the driver — larger
        #     by the allocator's fragmentation/caching, and the number that
        #     actually decides which GPU the run fits on.  Both are peaks since
        #     the reset below (reset_peak_memory_stats sets peak := current, so
        #     the already-loaded model and checkpoint stay counted); both miss
        #     memory taken outside the torch allocator — the CUDA context and
        #     nvdiffrast's own buffers (see Meshes' RasterizeCudaContext).
        #   Everything is scoped to self.device: the no-arg calls act on the
        #   *current* device, which is cuda:0 regardless of where we train.
        import time
        _mem_dev = torch.device(self.device) if torch.cuda.is_available() else None
        if _mem_dev is not None and _mem_dev.type != "cuda":
            _mem_dev = None
        _cuda = _mem_dev is not None

        def _cuda_mem(fn):
            """fn(device) → bytes, or None if that device has no context yet."""
            if _mem_dev is None:
                return None
            try:
                return fn(_mem_dev)
            except RuntimeError:
                return None  # device never initialised → nothing was allocated

        _cuda_mem(torch.cuda.reset_peak_memory_stats)
        t_train_start = time.perf_counter()
        t_step_total = 0.0
        t_iter_total = 0.0
        n_train_samples = 0

        from tqdm import tqdm
        from o3b.cv.geometry.objects3d.dmtet_x_gaussians import DMTet_x_Gaussians
        for epoch in range(start_epoch, epochs):
            # NeMo train_epoch: from this epoch on the shared (category-level)
            # geometry is frozen — set_verts_requires_grad(False) both detaches
            # the marching-tets output and freezes the SDF MLP params, so shape
            # adaptation is left to the per-instance deform head. The vertex
            # features keep training (require_feats_grad below).
            if (epoch >= epoch_cat_verts_stop
                    and getattr(self.meshes, "verts_requires_grad", False)):
                logger.info(
                    f"MorpheusMethod.train: epoch {epoch} >= "
                    f"epoch_cat_verts_requires_grad_stop {epoch_cat_verts_stop}, "
                    f"freezing category verts."
                )
                self.meshes.set_verts_requires_grad(False)

            # end of the "previous" iteration for the first batch: the wait for
            # batch 0 (worker start-up, prefetch) belongs to the epoch, not to
            # whatever ran before it
            _t_iter_prev_end = time.perf_counter()
            # re-shuffles each rank's slice; without it every epoch would
            # replay the same per-rank permutation
            if sampler is not None:
                sampler.set_epoch(epoch)

            # gradient-accumulation state, reset every epoch: batches whose
            # gradients sit in .grad waiting for the next optimizer step, and
            # the running batch count that decides where those steps fall.
            # The window never spans an epoch boundary — a partial one is
            # flushed below, so the schedule changes (verts freeze,
            # appearance loss start) never mix into one update.
            accum_pending = 0
            accum_batches = 0
            bar = tqdm(loader, unit="batch", desc=f"train epoch {epoch + 1}/{epochs}",
                       disable=not is_main)
            for batch_idx, batch in enumerate(bar):
                # the previous step ended on a CUDA sync, so the device is
                # already quiescent here — no sync needed to start the clock
                _t_step_start = time.perf_counter()
                return_qualit = _wb is not None and batch_idx < qualit_log_batches
                # move the fields the loss tasks read onto the compute device
                batch.rgb = batch.rgb.to(self.device)
                batch.cam_tform4x4_obj = batch.cam_tform4x4_obj.to(self.device)
                if batch.cam_tform4x4_obj_ncds is not None:
                    batch.cam_tform4x4_obj_ncds = batch.cam_tform4x4_obj_ncds.to(self.device)
                batch.cam_intr4x4 = batch.cam_intr4x4.to(self.device)
                if batch.fo_mask is not None:
                    batch.fo_mask = batch.fo_mask.to(self.device)
                if batch.fo_mask_dt is not None:
                    batch.fo_mask_dt = batch.fo_mask_dt.to(self.device)
                # amodal mask + its DT (CamGeo2D3D's use_mask_amodal)
                if batch.fo_mask_amodal is not None:
                    batch.fo_mask_amodal = batch.fo_mask_amodal.to(self.device)
                if batch.fo_mask_amodal_dt is not None:
                    batch.fo_mask_amodal_dt = batch.fo_mask_amodal_dt.to(self.device)
                if batch.depth is not None:
                    batch.depth = batch.depth.to(self.device)
                category = batch.category
                B = batch.rgb.shape[0]

                # (B,) mesh/category index; batch.category holds names
                # (HouseCorr3DFrame) or ids
                def _cat_idx(b):
                    cat_b = category[b] if category is not None else 0
                    cat_name = cat_b if isinstance(cat_b, str) else self.categories[int(cat_b)]
                    return self.cat_to_idx[cat_name]
                objects_ids = torch.tensor([_cat_idx(b) for b in range(B)],
                                           dtype=torch.long, device=self.device)

                # re-extract mesh verts/feats from the SDF/feat MLPs with
                # gradients (DMTet marching tets): without this the cached
                # init tensors are constants and only _feat_clutter trains.
                # Mirrors NeMo train_batch: require_grad is left to default to
                # meshes.verts_requires_grad, so the geometry stops taking
                # gradients after epoch_cat_verts_requires_grad_stop while
                # require_feats_grad=True keeps the vertex features training.
                if isinstance(self.meshes, DMTet_x_Gaussians):
                    self.meshes.update_dmtet(require_feats_grad=True)
                elif hasattr(self.meshes, "update_verts"):
                    self.meshes.update_verts(
                        require_grad=getattr(
                            self.meshes, "verts_requires_grad", True,
                        ),
                    )

                loss = torch.tensor(0.0, device=self.device)
                metrics: dict = {}
                qualit: dict = {}

                # featmaps are needed by the appearance loss (head featmap) and
                # by the instance deform head (backbone featmap); extract once
                need_app = task_appear is not None and epoch >= epoch_app_start
                need_inst_def = use_inst_def and epoch >= epoch_inst_def_start
                featmap = backbone_fm = None
                if need_app or need_inst_def:
                    featmap, backbone_fm = self._extract_featmaps(batch.rgb)

                # per-instance mesh deformation, threaded into both losses like
                # NeMo's train_step (get_geo_loss / appearance both receive it)
                instance_deform = (
                    self._get_instance_deform(backbone_fm, objects_ids)
                    if need_inst_def else None
                )

                if task_geo is not None:
                    # both tasks already scale their return by their own
                    # (possibly per-sub-loss) weight — see task docstrings.
                    # with return_qualit the task appends a dict of images
                    # (rendered vs. GT mask) to its (loss, metrics) return
                    geo_out = task_geo(
                        batch, meshes=self.meshes, objects_ids=objects_ids,
                        instance_deform=instance_deform,
                        return_qualit=return_qualit,
                    )
                    loss_geo, geo_metrics = geo_out[0], geo_out[1]
                    if len(geo_out) > 2:
                        qualit.update(geo_out[2])
                    loss = loss + loss_geo
                    metrics.update(geo_metrics)

                if task_obj_geo is not None:
                    # batch is only read by pcl_cd (for the GT meshes);
                    # return_qualit adds predicted-vs-GT object images
                    obj_out = task_obj_geo(
                        batch, meshes=self.meshes, objects_ids=objects_ids,
                        instance_deform=instance_deform,
                        return_qualit=return_qualit,
                    )
                    loss_obj, obj_metrics = obj_out[0], obj_out[1]
                    if len(obj_out) > 2:
                        qualit.update(obj_out[2])
                    loss = loss + loss_obj
                    metrics.update(obj_metrics)

                if need_app:
                    loss_app, app_metrics = task_appear(
                        batch, meshes=self.meshes, featmap=featmap,
                        objects_ids=objects_ids, instance_deform=instance_deform,
                    )
                    loss = loss + loss_app
                    metrics.update(app_metrics)

                # before epoch_app_start (or with all weights 0) the loss is a
                # constant zero with no graph — nothing to backpropagate.
                # Whether to backpropagate is decided jointly: it is normally
                # the same on every rank (the schedule drives it, not the
                # data), but a rank that decided otherwise on its own would
                # leave the others waiting in the all-reduce until the job
                # times out.
                do_backward = loss.requires_grad
                if distributed:
                    do_backward = ddp.all_reduce_any(do_backward)
                if do_backward:
                    if loss.requires_grad:
                        # 1/N so the accumulated gradient is the mean over the
                        # window rather than its sum
                        (loss / batch_accumulate).backward()
                    accum_pending += 1
                accum_batches += 1

                # every rank runs the same batch count (DistributedSampler
                # pads its slices), so the step — and the all-reduce inside
                # it — lands on the same batch everywhere.
                if accum_batches % batch_accumulate == 0:
                    _optim_step()

                if _cuda:
                    torch.cuda.synchronize(_mem_dev)
                _t_step_end = time.perf_counter()
                t_step_total += _t_step_end - _t_step_start
                t_iter_total += _t_step_end - _t_iter_prev_end
                _t_iter_prev_end = _t_step_end
                n_train_samples += B

                metrics["loss"] = float(loss.detach())
                if _wb is not None:
                    wb_log = {f"train/{k}": v for k, v in metrics.items()}
                    wb_log["train/epoch"] = epoch
                    wb_log["train/lr"] = optimizer.param_groups[0]["lr"]
                    for k, v in qualit.items():
                        wb_log[f"train/qualit/{k}"] = _wb.Image(v)
                    _wb.log(wb_log)
                bar.set_postfix({k: round(v, 4) for k, v in metrics.items()})

            # the epoch's last window is usually partial (len(loader) is not a
            # multiple of batch_accumulate); flush it so those batches reach
            # the weights instead of leaking into the next epoch's first step,
            # where the schedule may already differ. Its gradient is scaled by
            # the full 1/batch_accumulate, so a short window simply produces a
            # proportionally smaller update.
            _optim_step()

            # decay the lr once per epoch (NeMo's schedule), after the epoch's
            # last update, and never below train.optimizer.lr_min
            if scheduler is not None:
                scheduler.step()
                _clamp_lr()

            # every rank writes into the same slurm log — say which one
            _rank_tag = f"[rank {rank}] " if distributed else ""
            logger.info(f"{_rank_tag}Epoch {epoch}/{epochs} " +
                        f"lr={optimizer.param_groups[0]['lr']:.2e} " +
                        " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

            # epoch is 0-based, so after finishing it the method stands at
            # epoch + 1 (NeMo's scheduler.last_epoch after scheduler.step())
            self.ckpt_epoch = epoch + 1

            # save every epoch so an interrupted run resumes where it stopped.
            # The replicas are identical (same init, averaged gradients), so
            # rank 0's state is the state — the others would only write the
            # same bytes over the same path.
            if ckpt_dir and is_main:
                import os
                self.save_checkpoint(os.path.join(ckpt_dir, "morpheus.ckpt"),
                                     epoch=epoch + 1)
                # NeMo additionally snapshots the category-level model at the
                # epoch its geometry freezes (nemo_cat.ckpt)
                if epoch + 1 == epoch_cat_verts_stop:
                    self.save_checkpoint(
                        os.path.join(ckpt_dir, "morpheus_cat.ckpt"),
                        epoch=epoch + 1,
                    )

        # ── final cost metrics ────────────────────────────────────────────────
        # Logged once, after the last epoch: W&B keeps the last value of every
        # key in the run summary, and nothing logs train/* during eval, so
        # these survive to `o3b bench fetch`.
        # n_train_samples counts this rank's samples only, while the wall clock
        # covers what all of them did in parallel: scale it to the global
        # sample count so the per-sample cost stays comparable across GPU
        # counts (that comparison is the point of the n*g* ablations).
        _n = max(n_train_samples * world_size, 1)
        cost_metrics = {
            "train/time_total_s": time.perf_counter() - t_train_start,
            "train/time_step_s_per_sample": t_step_total / _n,
            "train/time_step_s_per_sample_with_data_loading": t_iter_total / _n,
            "train/world_size": float(world_size),
            "train/batch_size_global": float(
                int(dl_cfg.get("batch_size", 8)) * world_size,
            ),
            # what one optimizer step actually averages over: the global batch
            # times the accumulation window
            "train/batch_accumulate_to_next_step": float(batch_accumulate),
            "train/batch_size_optim_step": float(
                int(dl_cfg.get("batch_size", 8)) * world_size * batch_accumulate,
            ),
        }
        _peak_alloc = _cuda_mem(torch.cuda.max_memory_allocated)
        if _peak_alloc is not None:
            cost_metrics["train/gpu_mem_peak_gb"] = _peak_alloc / 2 ** 30
            cost_metrics["train/gpu_mem_peak_reserved_gb"] = (
                _cuda_mem(torch.cuda.max_memory_reserved) / 2 ** 30
            )
        logger.info(f"MorpheusMethod.train: {'[rank %d] ' % rank if distributed else ''}"
                    + " ".join(f"{k.split('/')[-1]}={v:.4f}"
                               for k, v in cost_metrics.items()))
        if _wb is not None:
            _wb.log(cost_metrics)

        # the bench runner evaluates straight after this returns — enter it in
        # the same inference mode a checkpoint-only run starts in (NeMo test())
        self._set_eval_mode()
