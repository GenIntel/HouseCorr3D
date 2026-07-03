# Built on the custom pyFM fork vendored from DenseMatcher
# (https://github.com/TEA-Lab/DenseMatcher, densematcher/pyFM), see ./pyFM/.
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from housecorr3dv2.method.functional_maps.pyFM.mesh import TriMesh
from housecorr3dv2.method.functional_maps.pyFM.functional import FunctionalMapping

# tuned DenseMatcher reference weights; lower n_ev generally works better
DEFAULT_FIT_PARAMS = {
    "w_descr": 1e4,
    "w_lap": 1e3,        # isometric (length preservation), 100-1000
    "w_dcomm": 0e0,      # commutativity with descriptors
    "w_orient": 0,       # preserves mapping chirality; 0 is faster
    "w_area": 0,         # area preservation
    "w_conformal": 0e1,  # conformality
    "w_p2p": 0,
    "w_stochastic": 0,
    "w_ent": 1e-1,
    "w_range01": 0,
    "w_sumto1": 1e1,
    "optinit": "zeros",
}


def compute_surface_map(
    verts1: np.ndarray,
    faces1: np.ndarray,
    verts2: np.ndarray,
    faces2: np.ndarray,
    c1: Optional[np.ndarray] = None,
    c2: Optional[np.ndarray] = None,
    n_ev: int = 15,
    descr_type: str = "neural",
    n_descr: Optional[int] = None,
    optimizer: str = "L-BFGS-B",
    maxiter: int = 5000,
    fit_params: Optional[dict] = None,
    icp_refine: bool = False,
    icp_nit: int = 10,
    verbose: bool = False,
) -> Tuple[FunctionalMapping, np.ndarray]:
    """Fit the DenseMatcher custom functional map between two meshes.

    mesh1 = source, mesh2 = target. descr_type "neural" injects c1/c2 (n_i, F)
    per-vertex features as descriptors; "HKS"/"WKS" use intrinsic descriptors.

    Returns:
        model:    fitted FunctionalMapping (mapped_indicator / eta populated)
        score_21: (n2, n1) soft correspondence scores, mapped_indicator * eta
    """
    assert descr_type in ("neural", "HKS", "WKS")
    mesh1 = TriMesh(np.asarray(verts1, dtype=np.float64), np.asarray(faces1, dtype=np.int64))
    mesh2 = TriMesh(np.asarray(verts2, dtype=np.float64), np.asarray(faces2, dtype=np.int64))

    if descr_type == "neural":
        if c1 is None or c2 is None:
            raise ValueError("descr_type='neural' requires per-vertex features c1/c2.")
        process_params = {
            "n_ev": (n_ev, n_ev),
            "n_descr": c1.shape[1],
            "landmarks": None,
            "descr1": np.asarray(c1, dtype=np.float64),
            "descr2": np.asarray(c2, dtype=np.float64),
            "subsample_step": 1,
        }
    elif descr_type == "HKS":
        process_params = {
            "n_ev": (n_ev, n_ev),
            "n_descr": n_descr if n_descr is not None else 16,
            "landmarks": None,
            "descr_type": "HKS",
            "subsample_step": 1,
        }
    else:  # WKS
        process_params = {
            "n_ev": (n_ev, n_ev),
            "n_descr": n_descr if n_descr is not None else 2048,
            "landmarks": None,
            "descr_type": "WKS",
            "subsample_step": 1,
        }

    model = FunctionalMapping(mesh1, mesh2, partial=False, optimizer=optimizer)
    model.preprocess(**process_params, verbose=verbose)

    params = dict(DEFAULT_FIT_PARAMS)
    if fit_params:
        params.update(fit_params)
    params.setdefault("maxiter", maxiter)
    model.fit(**params, verbose=verbose)

    if icp_refine:
        model.icp_refine(nit=icp_nit, overwrite=True)

    model.get_p2p(n_jobs=1)  # sets model.mapped_indicator from the (refined) FM
    score_21 = model.mapped_indicator * model.eta[..., None]  # (n2, n1)
    return model, score_21


def fm_aligned_features(model: FunctionalMapping) -> Tuple[np.ndarray, np.ndarray]:
    """Per-vertex spectral embeddings aligned by the functional map.

    emb1 = Phi1 @ FM.T (n1, k2), emb2 = Phi2 (n2, k2). Nearest neighbours between
    the rows recover the functional-map point-to-point correspondence.
    """
    FM = model.FM
    k2, k1 = FM.shape
    emb1 = model.mesh1.eigenvectors[:, :k1] @ FM.T
    emb2 = model.mesh2.eigenvectors[:, :k2]
    return emb1, emb2


def fm_p2p_12(score_21: np.ndarray) -> np.ndarray:
    """Point-to-point map mesh1 -> mesh2: best-scoring mesh2 vertex per mesh1 vertex."""
    return score_21.argmax(axis=0)


def hungarian_assignment(score_21: np.ndarray, eta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One-to-one matching maximising the soft correspondence scores.

    Returns (idx1, idx2): matched (mesh1, mesh2) vertex index pairs, len = min(n1, n2).
    """
    idx2, idx1 = linear_sum_assignment(score_21 - 1000 * (1 - eta[..., None]), maximize=True)
    return idx1, idx2


def hungarian_precise_assignment(model: FunctionalMapping) -> Tuple[np.ndarray, np.ndarray]:
    """One-to-one matching maximising the precise (barycentric) map weights.

    Returns (idx1, idx2): matched (mesh1, mesh2) vertex index pairs, len = min(n1, n2).
    """
    P21 = model.get_precise_map().toarray()  # (n2, n1)
    idx2, idx1 = linear_sum_assignment(
        P21 * model.eta[..., None] - 1000 * (1 - model.eta[..., None]), maximize=True
    )
    return idx1, idx2
