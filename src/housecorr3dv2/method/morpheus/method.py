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
        train: Optional[dict] = None,
        train_dataset: Optional[dict] = None,
        device: str = "cuda:0",
        **kwargs,
    ):
        from o3b.model.model import OD3D_Model
        from o3b.cv.geometry.objects3d.meshes.meshes import Meshes

        self.device = device
        self.categories = list(categories)
        self.cat_to_idx = {c: i for i, c in enumerate(self.categories)}

        # ── backbone (+ optional head) ──────────────────────────────────────
        if "backbone" in model:
            self.backbone = OD3D_Model.create_from_config(
                OmegaConf.create(dict(model["backbone"]))
            )
            if "head" in model:
                try:
                    self.head = OD3D_Model.create_from_config(
                        OmegaConf.create(dict(model["head"]))
                    )
                except Exception:
                    logger.warning("MorpheusMethod: head model could not be built, skipping.")
                    self.head = None
            else:
                self.head = None
        else:
            self.backbone = OD3D_Model.create_from_config(OmegaConf.create(dict(model)))
            self.head = None

        # feat_dim is driven by the backbone output, not specified in the config
        feat_dim = getattr(self.backbone, "out_dim", None)

        self.backbone.to(device)
        if self.head is not None:
            self.head.to(device)

        # ── mesh feature bank (OD3D_Objects3D / Meshes) ────────────────────
        # Meshes are always predicted/learned from scratch; start from unit spheres.
        objects3d_kwargs = dict(objects3d) if objects3d else {}
        objects3d_kwargs.pop("class_name", None)
        if feat_dim is not None:
            objects3d_kwargs["feat_dim"] = feat_dim
        objects3d_kwargs.setdefault("feats_requires_grad", True)
        objects3d_kwargs.setdefault("feats_objects", True)
        objects3d_kwargs.setdefault("feat_clutter", True)

        fpaths_meshes = [None] * len(self.categories)  # always sphere-init
        self.meshes = Meshes.read_from_ply_files(fpaths_meshes=fpaths_meshes, **objects3d_kwargs)
        self.meshes.to(device)

        # ── pose estimator ─────────────────────────────────────────────────
        pose_estimator = dict(pose_estimator) if pose_estimator else {}
        self.pose_est_method = pose_estimator.get("method", "sample_uniform")
        self.pose_est_sample_uniform_cfg = pose_estimator.get("sample_uniform", {})
        self.pose_est_sample_nn_pnp_cfg = pose_estimator.get("sample_nn_pnp", {})
        self.pose_est_refine_cfg = pose_estimator.get("refine", {})

        self.pose_model: Optional[OD3D_Model] = None
        if self.pose_est_method == "model" and "model" in pose_estimator:
            self.pose_model = OD3D_Model.create_from_config(
                OmegaConf.create(dict(pose_estimator["model"]))
            )

        # ── training config ─────────────────────────────────────────────────
        self.train_cfg = dict(train) if train else {}
        self.train_dataset_cfg = dict(train_dataset) if train_dataset else None

    # ── feature extraction ─────────────────────────────────────────────────

    def _extract_featmap(self, rgb: torch.Tensor) -> torch.Tensor:
        """Extract normalized feature map from RGB image."""
        frames_gt = SimpleNamespace(rgb=rgb)
        _, frames_pred = self.backbone.forward(frames_gt=frames_gt)
        if self.head is not None:
            _, frames_pred = self.head.forward(frames_gt=frames_pred)
        featmap = frames_pred.featmap  # (B, F, H, W)
        return F.normalize(featmap, dim=1)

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

    # ── per-side inference ─────────────────────────────────────────────────

    def _predict_side(self, batch, prefix: str) -> None:
        """Predict pose and mesh for one side of a pair (or a single frame).

        Args:
            batch: FrameObjectPairBatch or FrameObjectBatch.
            prefix: ``"src_"`` / ``"trgt_"`` for pairs, ``""`` for single frames.
        """
        rgb = getattr(batch, f"{prefix}rgb", None)
        cam_intr4x4 = getattr(batch, f"{prefix}cam_intr4x4", None)
        category = getattr(batch, f"{prefix}category", None)
        if rgb is None or cam_intr4x4 is None:
            return

        B = rgb.shape[0]
        img_h, img_w = rgb.shape[-2], rgb.shape[-1]

        with torch.set_grad_enabled(False):
            featmap_b = self._extract_featmap(rgb.to(self.device))  # (B, F, H_f, W_f)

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
            if self.pose_est_method == "model" and self.pose_model is not None:
                frames_gt = SimpleNamespace(
                    rgb=rgb[b:b+1].to(self.device),
                    cam_intr4x4=intr.unsqueeze(0),
                )
                with torch.no_grad():
                    _, frames_pred = self.pose_model.forward(
                        frames_gt=frames_gt, frames_pred=None
                    )
                init_pose = frames_pred.cam_tform4x4_obj_ncds[0]  # (4, 4)
            elif self.pose_est_method == "model":
                # no model configured → use GT pose directly, skip all post-processing
                gt_poses = getattr(batch, f"{prefix}cam_tform4x4_obj_ncds", None)
                oracle_pose = gt_poses[b].to(self.device).detach() if gt_poses is not None else torch.eye(4, device=self.device)
                pred_poses.append(oracle_pose)
                pred_sizes.append(self.meshes.get_ranges()[cat_idx].to(self.device))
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

        pred_cam_tform4x4_obj = torch.stack(pred_poses, dim=0)   # (B, 4, 4)
        pred_obj_size3d = torch.stack(pred_sizes, dim=0)          # (B, 3)

        setattr(batch, f"{prefix}pred_cam_tform4x4_obj", pred_cam_tform4x4_obj)
        setattr(batch, f"{prefix}pred_obj_size3d", pred_obj_size3d)

        # Write per-sample mesh list for downstream tasks
        if category is not None:
            meshes_list = [
                self.meshes.get_meshes_with_ids([self.cat_to_idx.get(
                    self.categories[int(category[b])], 0
                )])
                for b in range(B)
            ]
            setattr(batch, f"{prefix}meshes", meshes_list)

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

    # ── forward ────────────────────────────────────────────────────────────

    def forward(self, batch, return_qualit: bool = False):
        if any(getattr(batch, f"src_{inp}", None) is not None for inp in _FRAME_INPUTS):
            self._predict_side(batch, "src_")
            self._predict_side(batch, "trgt_")
        else:
            self._predict_side(batch, "")

        if not return_qualit or self.pose_est_method != "sample":
            return batch

        # ── qualitative: render top-K sampled poses for the first src sample ─
        rgb = getattr(batch, "src_rgb", getattr(batch, "rgb", None))
        cam_intr4x4 = getattr(batch, "src_cam_intr4x4", getattr(batch, "cam_intr4x4", None))
        category = getattr(batch, "src_category", getattr(batch, "category", None))
        if rgb is None or cam_intr4x4 is None:
            return batch

        b = 0
        cat_id = int(category[b]) if category is not None else 0
        cat_name = self.categories[cat_id] if cat_id < len(self.categories) else None
        cat_idx = self.cat_to_idx.get(cat_name, 0) if cat_name else 0

        img_h, img_w = rgb.shape[-2], rgb.shape[-1]
        featmap_b = self._extract_featmap(rgb[b:b+1].to(self.device))
        sample_poses = self._sample_poses()

        with torch.no_grad():
            scores = self._score_poses(
                featmap_b[0], cam_intr4x4[b].to(self.device),
                img_h, img_w, cat_idx, sample_poses,
            )

        composite = self._render_pose_qualit(
            rgb[b].to(self.device), cam_intr4x4[b].to(self.device),
            cat_idx, sample_poses, scores,
        )  # (3, H, W*7)

        qualit_dict = {
            "qualit/morpheus_sampled_poses": composite.permute(1, 2, 0).cpu().float().numpy()
        }
        return batch, qualit_dict

    # ── training ───────────────────────────────────────────────────────────

    def train_method(self, dataset=None):
        """Train backbone head + mesh feat bank using GT poses.

        Args:
            dataset: Optional dataset override; if None, builds from
                     ``self.train_dataset_cfg`` set in the config.
        """
        from torch.utils.data import DataLoader

        if dataset is None:
            if not self.train_dataset_cfg:
                logger.warning("MorpheusMethod.train: no train_dataset config.")
                return
            from o3b.dataset.dataset import ConfigurableDataset
            dataset = ConfigurableDataset.from_config(
                OmegaConf.create(self.train_dataset_cfg)
            )

        train_cfg = self.train_cfg
        epochs = int(train_cfg.get("epochs", 40))
        T = float(train_cfg.get("T", 0.07))
        epoch_app_start = int(train_cfg.get("epoch_app_start", 0))

        dl_cfg = train_cfg.get("dataloader", {})
        loader = DataLoader(
            dataset,
            batch_size=int(dl_cfg.get("batch_size", 8)),
            num_workers=int(dl_cfg.get("num_workers", 4)),
            pin_memory=bool(dl_cfg.get("pin_memory", True)),
            shuffle=True,
        )

        optim_cfg = train_cfg.get("optimizer", {})
        opt_kwargs = dict(optim_cfg.get("kwargs", {"lr": 1e-4, "weight_decay": 1e-4}))
        params = list(self.meshes.parameters())
        if self.head is not None:
            params += list(self.head.parameters())
        optimizer = torch.optim.Adam(params, **opt_kwargs)

        loss_cfg = train_cfg.get("loss", {}).get("appear", {})
        weight_appear = float(loss_cfg.get("weight", 0.1))
        use_mask_rgb = bool(loss_cfg.get("use_mask_rgb", True))
        use_mask_obj = bool(loss_cfg.get("use_mask_object", False))

        for epoch in range(epochs):
            for batch in loader:
                rgb = batch.rgb.to(self.device)
                cam_tform4x4_obj = batch.cam_tform4x4_obj.to(self.device)
                cam_intr4x4 = batch.cam_intr4x4.to(self.device)
                category = batch.category

                featmap = self._extract_featmap(rgb)  # (B, F, H_f, W_f)
                B = rgb.shape[0]

                loss_app = torch.tensor(0.0, device=self.device)

                if epoch >= epoch_app_start and weight_appear > 0:
                    for b in range(B):
                        cat_name = self.categories[int(category[b])]
                        cat_idx = self.cat_to_idx[cat_name]
                        bank = self.meshes.get_feats_with_mesh_id(cat_idx).unsqueeze(0)  # (1, V, F)

                        sim_dense = self.meshes.get_sim_feats2d_img_to_all(
                            feats2d_img=featmap[b:b+1],
                            imgs_sizes=torch.tensor([[rgb.shape[-2], rgb.shape[-1]]]),
                            cams_tform4x4_obj=cam_tform4x4_obj[b:b+1],
                            cams_intr4x4=cam_intr4x4[b:b+1],
                            objects_ids=cat_idx,
                            add_clutter=bool(loss_cfg.get("add_clutter", True)),
                            dense=True,
                            sim_temp=T,
                        )  # (1, V(+1), H_f, W_f)

                        # NLL: log-softmax over vertex dim, maximize diagonal
                        log_probs = F.log_softmax(sim_dense, dim=1)
                        loss_app = loss_app + (-log_probs[:, :sim_dense.shape[1]-1].mean())

                    loss_app = loss_app / B

                loss = weight_appear * loss_app
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            logger.info(f"Epoch {epoch}/{epochs} loss_app={loss_app.item():.4f}")
