from __future__ import annotations

import logging
from typing import Optional

import torch

from housecorr3dv2.method.method import Method, register_method

logger = logging.getLogger(__name__)

ASSIGNMENTS = ("fmap", "fm_model", "hungarian", "hungarian_precise")


@register_method("FunctionalMapsMethod")
class FunctionalMapsMethod(Method):
    """Align per-vertex mesh features via functional maps (DenseMatcher pyFM fork).

    Fits a functional map per src/trgt mesh pair (input verts3d_feats as
    descriptors) and replaces the batch features so the downstream
    nearest-neighbour task (src feat -> nearest trgt feat) consumes them as-is.

    assignment:
      fmap              — aligned spectral embeddings (src = Phi1 FM^T, trgt = Phi2);
                          NN in this space is the soft functional-map correspondence
      fm_model          — src->trgt p2p map from the model's soft correspondence
                          scores (mapped_indicator * eta), one-hot features
      hungarian         — one-to-one Hungarian matching on the soft scores, one-hot
      hungarian_precise — Hungarian on the precise (barycentric) map, one-hot

    One-hot features live in target-vertex index space: src vertex i gets
    onehot(assigned trgt vertex), trgt vertex j gets onehot(j), so NN reproduces
    the assignment exactly. Unmatched src vertices (Hungarian with n_src > n_trgt)
    are masked out via src_verts3d_feats_mask.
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
        self.verbose = verbose

    def forward(self, batch, return_qualit: bool = False):
        from housecorr3dv2.method.functional_maps.fm import (
            compute_surface_map,
            fm_aligned_features,
            fm_p2p_12,
            hungarian_assignment,
            hungarian_precise_assignment,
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
        onehot = self.assignment != "fmap"
        F_new = V_trgt_max if onehot else self.num_eigenvectors

        ref = src_feats if src_feats is not None else batch.src_verts3d
        dev, dtype = ref.device, torch.float32
        new_src = torch.zeros(B, V_src_max, F_new, dtype=dtype)
        new_trgt = torch.zeros(B, V_trgt_max, F_new, dtype=dtype)
        new_src_mask = torch.zeros(B, V_src_max, dtype=torch.bool)
        new_trgt_mask = torch.zeros(B, V_trgt_max, dtype=torch.bool)

        for b in range(B):
            sm, tm = src_meshes[b], trgt_meshes[b]
            if sm is None or tm is None:
                logger.warning(f"FunctionalMapsMethod: missing mesh for pair {b}; skipping.")
                continue
            n1 = sm.verts.shape[0]
            n2 = tm.verts.shape[0]

            c1 = c2 = None
            if self.descr_type == "neural":
                c1 = src_feats[b, :n1].detach().cpu().float().numpy()
                c2 = trgt_feats[b, :n2].detach().cpu().float().numpy()

            model, score_21 = compute_surface_map(
                sm.verts.detach().cpu().numpy(),
                sm.faces.detach().cpu().numpy(),
                tm.verts.detach().cpu().numpy(),
                tm.faces.detach().cpu().numpy(),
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

            if self.assignment == "fmap":
                emb1, emb2 = fm_aligned_features(model)
                new_src[b, :n1] = torch.from_numpy(emb1).to(dtype)
                new_trgt[b, :n2] = torch.from_numpy(emb2).to(dtype)
                new_src_mask[b, :n1] = True
                new_trgt_mask[b, :n2] = True
                continue

            # one-hot in target-vertex index space
            new_trgt[b, :n2] = torch.eye(n2, V_trgt_max, dtype=dtype)
            new_trgt_mask[b, :n2] = True
            if self.assignment == "fm_model":
                p2p12 = torch.from_numpy(fm_p2p_12(score_21)).long()  # (n1,)
                new_src[b, torch.arange(n1), p2p12] = 1.0
                new_src_mask[b, :n1] = True
            else:
                if self.assignment == "hungarian":
                    idx1, idx2 = hungarian_assignment(score_21, model.eta)
                else:  # hungarian_precise
                    idx1, idx2 = hungarian_precise_assignment(model)
                idx1 = torch.from_numpy(idx1).long()
                idx2 = torch.from_numpy(idx2).long()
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
