from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch

from housecorr3dv2.method.method import Method, register_method

logger = logging.getLogger(__name__)


@register_method("GeCoMethod")
class GeCoMethod(Method):
    """Align per-vertex mesh features via GeCo geometrically consistent matching.

    Computes a globally optimal, geometrically consistent src->trgt matching per
    mesh pair (GeCo product-graph formulation, gurobi or HiGHS solver, using the
    input verts3d_feats dissimilarities as costs) and replaces the batch features
    so the downstream nearest-neighbour task reproduces the matching.

    Meshes are vertex-welded before matching: textured mc* meshes duplicate
    vertices along xatlas UV seams, cutting the surface into charts. Matching
    runs on the welded (watertight) mesh with seam-duplicate features averaged
    and is lifted back to full resolution.

    encoding:
      src_coords — src vertex i gets its own 3D coordinates; trgt vertex j gets
                   the coordinates of its GeCo-matched src vertex, so NN realises
                   the map in source-coordinate space (dense, 3-dim features)
      onehot     — src vertex i gets onehot(matched trgt vertex), trgt vertex j
                   gets onehot(j); unmatched src vertices are masked out
    """

    def __init__(
        self,
        lp_relax: bool = True,
        resolve_coupling: bool = True,
        max_depth: int = 2,
        time_limit: float = 300.0,
        solver: str = "highs",
        num_faces: Optional[int] = 200,
        encoding: str = "src_coords",
        feature_loss: str = "robust",
        robust_alpha: float = 2.0,
        robust_scale: float = 0.3,
        gurobi_params: Optional[dict] = None,
        gurobi_env_params: Optional[dict] = None,
        gurobi_license_file: Optional[str] = None,
        verbose: bool = False,
        **kwargs,
    ):
        if feature_loss not in ("robust", "l2"):
            raise ValueError(f"feature_loss must be 'robust' or 'l2', got {feature_loss!r}")
        if solver not in ("gurobi", "highs"):
            raise ValueError(f"solver must be 'gurobi' or 'highs', got {solver!r}")
        if encoding not in ("src_coords", "onehot"):
            raise ValueError(f"encoding must be 'src_coords' or 'onehot', got {encoding!r}")
        self.encoding = encoding
        self.lp_relax = lp_relax
        self.resolve_coupling = resolve_coupling
        self.max_depth = max_depth
        self.time_limit = time_limit
        self.solver = solver
        self.num_faces = num_faces
        self.feature_loss = feature_loss
        self.robust_alpha = robust_alpha
        self.robust_scale = robust_scale
        self.gurobi_params = dict(gurobi_params) if gurobi_params is not None else None
        self.gurobi_env_params = dict(gurobi_env_params) if gurobi_env_params is not None else None
        self.gurobi_license_file = gurobi_license_file
        self.verbose = verbose

    def forward(self, batch, return_qualit: bool = False):
        from housecorr3dv2.method.geco.solver import (
            compute_geco_matching,
            decimate_mesh,
            dedupe_point_map,
            feature_difference_matrix,
        )
        from housecorr3dv2.method.mesh_match_utils import mean_by_index, weld_mesh

        src_meshes = batch.src_meshes
        trgt_meshes = batch.trgt_meshes
        if src_meshes is None or trgt_meshes is None:
            raise ValueError(
                "GeCoMethod requires per-sample meshes; add 'mesh' to "
                "dataset.object_modalities."
            )
        src_feats = batch.src_verts3d_feats
        trgt_feats = batch.trgt_verts3d_feats
        if src_feats is None or trgt_feats is None:
            raise ValueError(
                "GeCoMethod requires verts3d_feats; add 'verts3d_feats' to "
                "dataset.object_modalities."
            )
        if src_feats.dim() != 3:
            raise ValueError(f"expected (B, V, F) verts3d_feats, got {tuple(src_feats.shape)}")

        B = len(src_meshes)
        V_src_max = batch.src_verts3d.shape[1]
        V_trgt_max = batch.trgt_verts3d.shape[1]
        F_new = 3 if self.encoding == "src_coords" else V_trgt_max

        dev, dtype = src_feats.device, torch.float32
        new_src = torch.zeros(B, V_src_max, F_new, dtype=dtype)
        new_trgt = torch.zeros(B, V_trgt_max, F_new, dtype=dtype)
        new_src_mask = torch.zeros(B, V_src_max, dtype=torch.bool)
        new_trgt_mask = torch.zeros(B, V_trgt_max, dtype=torch.bool)

        for b in range(B):
            sm, tm = src_meshes[b], trgt_meshes[b]
            if sm is None or tm is None:
                logger.warning(f"GeCoMethod: missing mesh for pair {b}; skipping.")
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
            # cut the surface into charts; weld so the matching sees the closed
            # surface, with features averaged over duplicates
            sv_w, sf_w, inv1, _ = weld_mesh(sv, sf)
            tv_w, tf_w, inv2, rep2 = weld_mesh(tv, tf_)
            f1_w = mean_by_index(f1, inv1, len(sv_w))
            f2_w = mean_by_index(f2, inv2, len(tv_w))

            # GeCo's product-graph LP is only tractable on coarse meshes (the
            # reference matches ~100-face shapes): match decimated meshes, then
            # lift the map back to full resolution via nearest vertices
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
            )
            try:
                point_map = compute_geco_matching(
                    sv_d,
                    sf_d,
                    tv_d,
                    tf_d,
                    feature_difference,
                    lp_relax=self.lp_relax,
                    resolve_coupling=self.resolve_coupling,
                    max_depth=self.max_depth,
                    time_limit=self.time_limit,
                    solver=self.solver,
                    gurobi_params=self.gurobi_params,
                    gurobi_env_params=self.gurobi_env_params,
                    gurobi_license_file=self.gurobi_license_file,
                    verbose=self.verbose,
                )  # (M, 2) [src_idx, trgt_idx] on the (decimated) meshes
            except Exception as exc:
                logger.warning(
                    f"GeCoMethod: matching failed for pair {b} ({exc}); "
                    f"falling back to feature nearest-neighbour."
                )
                point_map = np.stack(
                    [np.arange(feature_difference.shape[0]), feature_difference.argmin(axis=1)],
                    axis=1,
                )

            if self.encoding == "src_coords":
                # src vertex -> its own coordinates; trgt vertex -> coordinates of
                # its matched src vertex: every full-res trgt vertex adopts the
                # src coordinate of its nearest matched (decimated) trgt vertex
                pm_y = dedupe_point_map(point_map, feature_difference, axis=1)
                matched_trgt_pos = torch.from_numpy(tv_d[pm_y[:, 1]]).float()   # (M, 3)
                matched_src_coord = torch.from_numpy(sv_d[pm_y[:, 0]]).float()  # (M, 3)
                nn_match = torch.cdist(
                    torch.from_numpy(tv).float(), matched_trgt_pos
                ).argmin(dim=1)  # (n2,)
                new_src[b, :n1] = torch.from_numpy(sv).float()
                new_trgt[b, :n2] = matched_src_coord[nn_match]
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
