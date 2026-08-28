from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch

from housecorr3dv2.method.method import Method, register_method

logger = logging.getLogger(__name__)

ASSIGNMENTS = ("fmap", "hungarian", "hungarian_precise")


@register_method("FunctionalMapsMethod")
class FunctionalMapsMethod(Method):
    """Align per-vertex mesh features via functional maps (DenseMatcher pyFM fork).

    Fits a functional map per src/trgt mesh pair (input verts3d_feats as
    descriptors) and replaces the batch features so the downstream
    nearest-neighbour task (src feat -> nearest trgt feat) consumes them as-is.

    Meshes are vertex-welded before fitting: textured mc* meshes duplicate
    vertices along xatlas UV seams, cutting the surface into charts that the
    LBO eigenbasis sees as boundary cuts. The map is fitted on the welded
    (watertight) mesh with seam-duplicate features averaged, then lifted back
    to full resolution.

    normalize_mesh_range: if set, each welded mesh (src/trgt independently) is
    bbox-centered and isotropically rescaled to fit within
    [-normalize_mesh_range, +normalize_mesh_range] before the functional map
    is fitted — this only affects the geometry seen by compute_surface_map
    (LBO eigenvalues, fit_params scale); the emitted NOCS coordinates keep the
    original mesh scale. null keeps the native NOCS-0c scale.

    assignment:
      fmap              — trgt->src p2p map from the model's soft correspondence
                          scores (mapped_indicator * eta): each trgt vertex is
                          mapped to its argmax-scoring src vertex (DenseMatcher's
                          vanilla forward map, dense over trgt)
      hungarian         — one-to-one Hungarian matching on the soft scores
                          (in welded space). Src vertices whose welded vertex
                          is unmatched (when n_src_w > n_trgt_w) are masked
                          out via src_verts3d_feats_mask
      hungarian_precise — Hungarian on the precise (barycentric) map instead
                          of the (n_trgt, n_src) soft scores before the
                          assignment

    Encoding: src vertex i gets its own local NOCS coordinates (mesh verts
    are already NOCS-0c normalised, so no transform is applied); trgt vertex
    j gets the NOCS coordinates of its functional-map-matched src vertex, so
    NN realises the map in NOCS-coordinate space (dense, 3-dim). Target
    vertices left unmatched by the assignment (e.g. Hungarian with
    n_src < n_trgt) adopt the coordinate of their spatially nearest matched
    target vertex.
    """

    def __init__(
        self,
        num_eigenvectors: int = 15,
        assignment: str = "fmap",
        descr_type: str = "neural",
        n_descr: Optional[int] = None,
        fit_params: Optional[dict] = None,
        optimizer: str = "L-BFGS-B",
        maxiter: int = 5000,
        icp_refine: bool = False,
        icp_nit: int = 10,
        normalize_mesh_range: Optional[float] = None,
        verbose: bool = False,
        **kwargs,
    ):
        if assignment not in ASSIGNMENTS:
            raise ValueError(f"assignment must be one of {ASSIGNMENTS}, got {assignment!r}")
        if descr_type not in ("neural", "WKS", "HKS"):
            raise ValueError(f"descr_type must be 'neural', 'WKS' or 'HKS', got {descr_type!r}")
        self.num_eigenvectors = num_eigenvectors
        self.assignment = assignment
        self.descr_type = descr_type
        self.n_descr = n_descr
        self.fit_params = dict(fit_params) if fit_params is not None else None
        self.optimizer = optimizer
        self.maxiter = maxiter
        self.icp_refine = icp_refine
        self.icp_nit = icp_nit
        self.normalize_mesh_range = normalize_mesh_range
        self.verbose = verbose

    def forward(self, batch, return_qualit: bool = False):
        from housecorr3dv2.method.functional_maps.fm import (
            compute_surface_map,
            fm_p2p_21,
            hungarian_assignment,
            hungarian_precise_assignment,
        )
        from housecorr3dv2.method.mesh_match_utils import (
            mean_by_index,
            normalize_mesh_to_range,
            weld_mesh,
        )

        src_meshes = batch.src_meshes
        trgt_meshes = batch.trgt_meshes
        if src_meshes is None or trgt_meshes is None:
            raise ValueError(
                "FunctionalMapsMethod requires per-sample meshes; add 'mesh' to "
                "dataset.object_modalities."
            )
        src_feats = batch.src_verts3d_feats
        trgt_feats = batch.trgt_verts3d_feats
        if self.descr_type == "neural" and (src_feats is None or trgt_feats is None):
            raise ValueError(
                "FunctionalMapsMethod with descr_type='neural' requires verts3d_feats; "
                "add 'verts3d_feats' to dataset.object_modalities or use descr_type WKS/HKS."
            )
        if src_feats is not None and src_feats.dim() != 3:
            raise ValueError(f"expected (B, V, F) verts3d_feats, got {tuple(src_feats.shape)}")

        B = len(src_meshes)
        V_src_max = batch.src_verts3d.shape[1]
        V_trgt_max = batch.trgt_verts3d.shape[1]

        ref = src_feats if src_feats is not None else batch.src_verts3d
        dev, dtype = ref.device, torch.float32
        new_src = torch.zeros(B, V_src_max, 3, dtype=dtype)
        new_trgt = torch.zeros(B, V_trgt_max, 3, dtype=dtype)
        new_src_mask = torch.zeros(B, V_src_max, dtype=torch.bool)
        new_trgt_mask = torch.zeros(B, V_trgt_max, dtype=torch.bool)

        for b in range(B):
            sm, tm = src_meshes[b], trgt_meshes[b]
            if sm is None or tm is None:
                logger.warning(f"FunctionalMapsMethod: missing mesh for pair {b}; skipping.")
                continue
            n1 = sm.verts.shape[0]
            n2 = tm.verts.shape[0]

            # textured mc* meshes carry xatlas UV-seam vertex duplicates that
            # cut the surface into charts, which the LBO eigenbasis sees as
            # boundary cuts; weld back to watertight connectivity and fit the
            # functional map in welded index space
            sv = sm.verts.detach().cpu().numpy()
            tv = tm.verts.detach().cpu().numpy()
            sv_w, sf_w, inv1, _ = weld_mesh(sv, sm.faces.detach().cpu().numpy())
            tv_w, tf_w, inv2, _ = weld_mesh(tv, tm.faces.detach().cpu().numpy())

            c1 = c2 = None
            if self.descr_type == "neural":
                # average features over welded duplicates
                c1 = mean_by_index(
                    src_feats[b, :n1].detach().cpu().float().numpy(), inv1, len(sv_w)
                )
                c2 = mean_by_index(
                    trgt_feats[b, :n2].detach().cpu().float().numpy(), inv2, len(tv_w)
                )

            sv_fit, tv_fit = sv_w, tv_w
            if self.normalize_mesh_range is not None:
                sv_fit = normalize_mesh_to_range(sv_w, self.normalize_mesh_range)
                tv_fit = normalize_mesh_to_range(tv_w, self.normalize_mesh_range)

            model, score_21 = compute_surface_map(
                sv_fit,
                sf_w,
                tv_fit,
                tf_w,
                c1=c1,
                c2=c2,
                n_ev=self.num_eigenvectors,
                descr_type=self.descr_type,
                n_descr=self.n_descr,
                optimizer=self.optimizer,
                maxiter=self.maxiter,
                fit_params=self.fit_params,
                icp_refine=self.icp_refine,
                icp_nit=self.icp_nit,
                verbose=self.verbose,
            )

            # assignment indices live in welded index space
            if self.assignment == "fmap":
                idx1 = torch.from_numpy(fm_p2p_21(score_21)).long()  # (nw2,)
                idx2 = torch.arange(len(tv_w))
            elif self.assignment == "hungarian":
                idx1_np, idx2_np = hungarian_assignment(score_21, model.eta)
                idx1, idx2 = torch.from_numpy(idx1_np).long(), torch.from_numpy(idx2_np).long()
            else:  # hungarian_precise
                idx1_np, idx2_np = hungarian_precise_assignment(model)
                idx1, idx2 = torch.from_numpy(idx1_np).long(), torch.from_numpy(idx2_np).long()

            # mesh verts are already NOCS-0c normalised — use them directly as
            # NOCS coordinates, no obj_ncds0c_tform4x4_obj transform needed.
            # src vertex -> its own NOCS coordinates; trgt vertex -> the NOCS
            # coordinates of its (welded) matched src vertex
            nocs_src_w = torch.from_numpy(sv_w).float()  # (nw1, 3)
            new_src[b, :n1] = sm.verts.detach().cpu().float()
            if self.assignment == "fmap":
                # dense trgt->src map: every welded trgt vertex is matched
                # directly and every src vertex remains a valid query
                new_trgt[b, :n2] = nocs_src_w[idx1][torch.from_numpy(inv2).long()]
                new_src_mask[b, :n1] = True
            else:
                matched_trgt_pos = torch.from_numpy(tv_w[idx2.numpy()]).float()  # (M, 3)
                matched_src_nocs = nocs_src_w[idx1]  # (M, 3)
                # every full-res trgt vertex adopts the src coordinate of its
                # nearest matched (welded) trgt vertex
                nn_match = torch.cdist(
                    torch.from_numpy(tv).float(), matched_trgt_pos
                ).argmin(dim=1)  # (n2,)
                new_trgt[b, :n2] = matched_src_nocs[nn_match]
                # Hungarian is one-to-one in welded space: full-res src verts
                # whose welded vertex is unmatched (n_src_w > n_trgt_w) are
                # masked out
                new_src_mask[b, :n1] = torch.from_numpy(np.isin(inv1, idx1.numpy()))
            new_trgt_mask[b, :n2] = True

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
