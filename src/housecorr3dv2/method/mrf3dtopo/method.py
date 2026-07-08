from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch

from housecorr3dv2.method.method import Method, register_method

logger = logging.getLogger(__name__)


def _apply_tform4x4(points: torch.Tensor, tform4x4: torch.Tensor) -> torch.Tensor:
    """Apply a (4,4) homogeneous transform to (N, 3) points."""
    ones = torch.ones(points.shape[0], 1, dtype=points.dtype, device=points.device)
    ph = torch.cat([points, ones], dim=1)  # (N, 4)
    return (tform4x4.to(points.dtype) @ ph.T).T[:, :3]


@register_method("MRF3DTopoMethod")
class MRF3DTopoMethod(Method):
    """Align per-vertex mesh features via a topology-robust MRF matching.

    Computes a geometrically consistent, topology-robust src->trgt matching
    per mesh pair (sm-mrf's triangle-wise Markov Random Field / graph-cut
    formulation, using the input verts3d_feats dissimilarities as costs) and
    replaces the batch features so the downstream nearest-neighbour task
    reproduces the matching.

    Meshes are vertex-welded before matching: textured mc* meshes duplicate
    vertices along xatlas UV seams, cutting the surface into charts. Matching
    runs on the welded (watertight) mesh with seam-duplicate features averaged
    and is lifted back to full resolution.

    encoding:
      src_nocs_coords — src vertex i gets its own local NOCS coordinates
                        (via obj_ncds0c_tform4x4_obj); trgt vertex j gets the
                        NOCS coordinates of its MRF-matched src vertex, so NN
                        realises the map in NOCS-coordinate space (dense, 3-dim)
      onehot          — src vertex i gets onehot(matched trgt vertex), trgt
                        vertex j gets onehot(j); unmatched src vertices masked

    feature_loss:
      robust — Barron robust loss over raw feature differences (default)
      l2     — plain Euclidean distance over raw feature differences
      rank   — mutual nearest-neighbour rank cost: cost[i,j] = max(rank of j
               among i's neighbours, rank of i among j's neighbours), rank 1 =
               nearest. If rank_cap_fraction is set, the cost is clipped to
               rank_cap_fraction * max(n_src, n_trgt) and divided by
               max(n_src, n_trgt), giving values in [0, rank_cap_fraction].
    """

    def __init__(
        self,
        cost_mode: str = "geodist_max",
        algorithm: int = 5,
        smooth_weight: float = 1000.0,
        unary_weight: float = 1.0,
        smooth_scale_before_robust: float = 0.1,
        robust_cost: int = 8,
        set_initial_lables: int = 4,
        lable_space_cycle_size: int = 4,
        lable_space_angle_thres: float = np.pi / 3,
        lable_space_degenerate: bool = True,
        same_label_cost: float = 0.0,
        label_order: int = 0,
        glue_solution: bool = True,
        max_iter: Optional[int] = None,
        num_faces: Optional[int] = 200,
        encoding: str = "src_nocs_coords",
        feature_loss: str = "robust",
        robust_alpha: float = 2.0,
        robust_scale: float = 0.3,
        rank_cap_fraction: Optional[float] = 0.1,
        verbose: bool = False,
        **kwargs,
    ):
        if feature_loss not in ("robust", "l2", "rank"):
            raise ValueError(f"feature_loss must be 'robust', 'l2' or 'rank', got {feature_loss!r}")
        if encoding not in ("src_nocs_coords", "onehot"):
            raise ValueError(
                f"encoding must be 'src_nocs_coords' or 'onehot', got {encoding!r}"
            )
        self.encoding = encoding
        self.cost_mode = cost_mode
        self.algorithm = algorithm
        self.smooth_weight = smooth_weight
        self.unary_weight = unary_weight
        self.smooth_scale_before_robust = smooth_scale_before_robust
        self.robust_cost = robust_cost
        self.set_initial_lables = set_initial_lables
        self.lable_space_cycle_size = lable_space_cycle_size
        self.lable_space_angle_thres = lable_space_angle_thres
        self.lable_space_degenerate = lable_space_degenerate
        self.same_label_cost = same_label_cost
        self.label_order = label_order
        self.glue_solution = glue_solution
        self.max_iter = max_iter
        self.num_faces = num_faces
        self.feature_loss = feature_loss
        self.robust_alpha = robust_alpha
        self.robust_scale = robust_scale
        self.rank_cap_fraction = rank_cap_fraction
        self.verbose = verbose

    def forward(self, batch, return_qualit: bool = False):
        from housecorr3dv2.method.mesh_match_utils import (
            decimate_mesh,
            dedupe_point_map,
            feature_difference_matrix,
            mean_by_index,
            weld_mesh,
        )
        from housecorr3dv2.method.mrf3dtopo.solver import compute_mrf_matching

        src_meshes = batch.src_meshes
        trgt_meshes = batch.trgt_meshes
        if src_meshes is None or trgt_meshes is None:
            raise ValueError(
                "MRF3DTopoMethod requires per-sample meshes; add 'mesh' to "
                "dataset.object_modalities."
            )
        src_feats = batch.src_verts3d_feats
        trgt_feats = batch.trgt_verts3d_feats
        if src_feats is None or trgt_feats is None:
            raise ValueError(
                "MRF3DTopoMethod requires verts3d_feats; add 'verts3d_feats' to "
                "dataset.object_modalities."
            )
        if src_feats.dim() != 3:
            raise ValueError(f"expected (B, V, F) verts3d_feats, got {tuple(src_feats.shape)}")

        src_ncds_tform = batch.src_obj_ncds0c_tform4x4_obj
        trgt_ncds_tform = batch.trgt_obj_ncds0c_tform4x4_obj
        if self.encoding == "src_nocs_coords" and (src_ncds_tform is None or trgt_ncds_tform is None):
            raise ValueError(
                "MRF3DTopoMethod with encoding='src_nocs_coords' requires "
                "obj_ncds0c_tform4x4_obj; add it to dataset.object_modalities."
            )

        B = len(src_meshes)
        V_src_max = batch.src_verts3d.shape[1]
        V_trgt_max = batch.trgt_verts3d.shape[1]
        F_new = 3 if self.encoding == "src_nocs_coords" else V_trgt_max

        dev, dtype = src_feats.device, torch.float32
        new_src = torch.zeros(B, V_src_max, F_new, dtype=dtype)
        new_trgt = torch.zeros(B, V_trgt_max, F_new, dtype=dtype)
        new_src_mask = torch.zeros(B, V_src_max, dtype=torch.bool)
        new_trgt_mask = torch.zeros(B, V_trgt_max, dtype=torch.bool)

        for b in range(B):
            sm, tm = src_meshes[b], trgt_meshes[b]
            if sm is None or tm is None:
                logger.warning(f"MRF3DTopoMethod: missing mesh for pair {b}; skipping.")
                continue
            n1 = sm.verts.shape[0]
            n2 = tm.verts.shape[0]

            sv = sm.verts.detach().cpu().numpy()
            sf = sm.faces.detach().cpu().numpy()
            tv = tm.verts.detach().cpu().numpy()
            tf_ = tm.faces.detach().cpu().numpy()
            f1 = src_feats[b, :n1].detach().cpu().float().numpy()
            f2 = trgt_feats[b, :n2].detach().cpu().float().numpy()

            # textured mc* meshes carry xatlas UV-seam vertex duplicates that
            # cut the surface into charts; weld so the matching (geodesics,
            # MRF smoothness) sees the closed surface, with features averaged
            # over duplicates
            sv_w, sf_w, inv1, rep1 = weld_mesh(sv, sf)
            tv_w, tf_w, inv2, rep2 = weld_mesh(tv, tf_)
            f1_w = mean_by_index(f1, inv1, len(sv_w))
            f2_w = mean_by_index(f2, inv2, len(tv_w))

            # sm-mrf's label space grows with mesh resolution: match decimated
            # meshes, then lift the map back to full resolution via nearest
            # vertices (same strategy as GeCoMethod)
            if self.num_faces is not None:
                sv_d, sf_d, src_birth = decimate_mesh(sv_w, sf_w, self.num_faces)
                tv_d, tf_d, trgt_birth = decimate_mesh(tv_w, tf_w, self.num_faces)
                f1_d, f2_d = f1_w[src_birth], f2_w[trgt_birth]
            else:
                sv_d, sf_d, src_birth = sv_w, sf_w, np.arange(len(sv_w))
                tv_d, tf_d, trgt_birth = tv_w, tf_w, np.arange(len(tv_w))
                f1_d, f2_d = f1_w, f2_w

            feature_difference = feature_difference_matrix(
                f1_d,
                f2_d,
                loss=self.feature_loss,
                robust_alpha=self.robust_alpha,
                robust_scale=self.robust_scale,
                rank_cap_fraction=self.rank_cap_fraction,
            )
            try:
                point_map = compute_mrf_matching(
                    sv_d,
                    sf_d,
                    tv_d,
                    tf_d,
                    feature_difference,
                    cost_mode=self.cost_mode,
                    algorithm=self.algorithm,
                    smooth_weight=self.smooth_weight,
                    unary_weight=self.unary_weight,
                    smooth_scale_before_robust=self.smooth_scale_before_robust,
                    robust_cost=self.robust_cost,
                    set_initial_lables=self.set_initial_lables,
                    lable_space_cycle_size=self.lable_space_cycle_size,
                    lable_space_angle_thres=self.lable_space_angle_thres,
                    lable_space_degenerate=self.lable_space_degenerate,
                    same_label_cost=self.same_label_cost,
                    label_order=self.label_order,
                    glue_solution=self.glue_solution,
                    max_iter=self.max_iter,
                    verbose=self.verbose,
                )  # (n1_dec, 2) [src_idx, trgt_idx] on the (decimated) meshes
            except Exception as exc:
                logger.warning(
                    f"MRF3DTopoMethod: matching failed for pair {b} ({exc}); "
                    f"falling back to feature nearest-neighbour."
                )
                point_map = np.stack(
                    [np.arange(feature_difference.shape[0]), feature_difference.argmin(axis=1)],
                    axis=1,
                )

            if self.encoding == "src_nocs_coords":
                nocs_src_full = _apply_tform4x4(sm.verts, src_ncds_tform[b])  # (n1, 3)

                # src vertex -> its own NOCS coordinates; trgt vertex -> the NOCS
                # coordinates of its matched src vertex: every full-res trgt
                # vertex adopts the src coordinate of its nearest matched
                # (decimated) trgt vertex
                pm_y = dedupe_point_map(point_map, feature_difference, axis=1)
                matched_trgt_pos = torch.from_numpy(tv_d[pm_y[:, 1]]).float()  # (M, 3)
                # (decimated) matched vertex -> welded vertex -> full-res rep
                matched_src_nocs = nocs_src_full[
                    torch.from_numpy(rep1[src_birth[pm_y[:, 0]]]).long()
                ]  # (M, 3)
                nn_match = torch.cdist(
                    torch.from_numpy(tv).float(), matched_trgt_pos
                ).argmin(dim=1)  # (n2,)
                new_src[b, :n1] = nocs_src_full
                new_trgt[b, :n2] = matched_src_nocs[nn_match]
                new_src_mask[b, :n1] = True
                new_trgt_mask[b, :n2] = True
                continue

            # onehot: one-hot in full-res target-vertex index space
            pm_x = dedupe_point_map(point_map, feature_difference, axis=0)
            # matched trgt vertex -> full-res index of its welded representative
            idx2_full = rep2[trgt_birth[pm_x[:, 1]]]
            if self.num_faces is not None:
                # src side: every full-res vertex adopts the match of its nearest
                # matched decimated vertex
                matched_pos = torch.from_numpy(sv_d[pm_x[:, 0]]).float()  # (M, 3)
                nn_match = torch.cdist(
                    torch.from_numpy(sv).float(), matched_pos
                ).argmin(dim=1)  # (n1,)
                idx1 = torch.arange(n1)
                idx2 = torch.from_numpy(idx2_full).long()[nn_match]
            else:
                # lift welded matches to all their full-res duplicates;
                # full-res verts of unmatched welded verts stay masked
                lifted = np.full(len(sv_w), -1, dtype=np.int64)
                lifted[pm_x[:, 0]] = idx2_full
                lifted = lifted[inv1]  # (n1,)
                idx1 = torch.from_numpy(np.flatnonzero(lifted >= 0)).long()
                idx2 = torch.from_numpy(lifted[lifted >= 0]).long()
            new_trgt[b, :n2] = torch.eye(n2, V_trgt_max, dtype=dtype)
            new_trgt_mask[b, :n2] = True
            new_src[b, idx1, idx2] = 1.0
            new_src_mask[b, idx1] = True

        # keep upstream invalidity (padding masks etc.)
        if batch.src_verts3d_feats_mask is not None:
            new_src_mask &= batch.src_verts3d_feats_mask.cpu().bool()
        if batch.trgt_verts3d_feats_mask is not None:
            new_trgt_mask &= batch.trgt_verts3d_feats_mask.cpu().bool()

        batch.src_verts3d_feats = new_src.to(dev)
        batch.trgt_verts3d_feats = new_trgt.to(dev)
        batch.src_verts3d_feats_mask = new_src_mask.to(dev)
        batch.trgt_verts3d_feats_mask = new_trgt_mask.to(dev)
        return batch
