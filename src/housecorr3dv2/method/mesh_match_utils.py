"""Shared mesh-matching helpers used by GeCoMethod, MRF3DTopoMethod and
FunctionalMapsMethod."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def weld_mesh(
    verts: np.ndarray, faces: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Merge exactly-coincident vertices (e.g. xatlas UV-seam duplicates).

    Textured mc* meshes from convert_mesh_to_mc duplicate vertices along UV
    seams, cutting the closed marching-cubes surface into charts; connectivity-
    based matching (LBO eigenbasis, geodesics) then sees the seams as boundary
    cuts. Welding restores watertight connectivity.

    Returns:
        verts_w: (Nw, 3) welded vertices (first occurrence per position)
        faces_w: (F, 3) faces remapped to welded indices
        inv:     (N,) welded index of each input vertex
        rep:     (Nw,) input index of each welded vertex's representative
    """
    _, first, inv = np.unique(
        verts.round(decimals=6), axis=0, return_index=True, return_inverse=True
    )
    inv = inv.reshape(-1)
    return verts[first], inv[faces], inv, first


def mean_by_index(values: np.ndarray, index: np.ndarray, n: int) -> np.ndarray:
    """Group-mean of (N, F) values over an (N,) index map into n groups."""
    out = np.zeros((n, values.shape[1]), dtype=np.float64)
    np.add.at(out, index, values.astype(np.float64))
    counts = np.bincount(index, minlength=n).astype(np.float64)
    return out / counts[:, None]


def _robust_lossfun(x: np.ndarray, alpha: float, scale: float) -> np.ndarray:
    """Barron's general robust loss (as used by Spider-Match's utils.misc)."""
    sq = np.square(x / scale)
    if alpha == 2:
        return 0.5 * sq
    if alpha == 0:
        return np.log1p(0.5 * sq)
    if alpha == -np.inf:
        return 1 - np.exp(-0.5 * sq)
    b = abs(alpha - 2)
    return (b / alpha) * (np.power(sq / b + 1.0, 0.5 * alpha) - 1.0)


def _rank_matrix(D: np.ndarray) -> np.ndarray:
    """Row-wise rank of each column in D, ascending (1 = nearest neighbour)."""
    order = np.argsort(D, axis=1, kind="stable")  # (n, m): column index by ascending dist
    rank = np.empty_like(order)
    ranks_seq = np.arange(1, D.shape[1] + 1)
    np.put_along_axis(rank, order, ranks_seq[None, :], axis=1)
    return rank  # (n, m), values in [1, m]


def rank_feature_difference_matrix(
    feat_x: np.ndarray,
    feat_y: np.ndarray,
    cap_fraction: Optional[float] = 0.1,
) -> np.ndarray:
    """Mutual nearest-neighbour rank cost between two feature sets.

    cost[i, j] = max(rank of y_j among x_i's neighbours,
                      rank of x_i among y_j's neighbours)
    with rank 1 = nearest neighbour. A true correspondence is cheap only if it
    is (close to) the mutual nearest neighbour in both directions.

    cap_fraction: if set, cost is clipped to cap_fraction * max_rank and then
    divided by max_rank (max_rank = max(n_x, n_y)), giving values in
    [0, cap_fraction]. If None, raw integer ranks (up to max_rank) are returned.
    """
    D = np.linalg.norm(feat_x[:, None, :] - feat_y[None, :, :], axis=2)  # (n_x, n_y)
    rank_fwd = _rank_matrix(D)          # (n_x, n_y): rank of y_j from x_i's view
    rank_bwd = _rank_matrix(D.T).T      # (n_x, n_y): rank of x_i from y_j's view
    cost = np.maximum(rank_fwd, rank_bwd).astype(np.float64)
    if cap_fraction is not None:
        max_rank = max(feat_x.shape[0], feat_y.shape[0])
        cost = np.minimum(cost, cap_fraction * max_rank) / max_rank
    return cost


def feature_difference_matrix(
    feat_x: np.ndarray,
    feat_y: np.ndarray,
    loss: str = "robust",
    robust_alpha: float = 2.0,
    robust_scale: float = 0.3,
    rank_cap_fraction: Optional[float] = 0.1,
) -> np.ndarray:
    """(n_x, n_y) per-vertex feature dissimilarities between two meshes."""
    assert loss in ("robust", "l2", "rank")
    if loss == "rank":
        return rank_feature_difference_matrix(feat_x, feat_y, cap_fraction=rank_cap_fraction)
    diff = feat_x[:, None, :] - feat_y[None, :, :]  # (n_x, n_y, F)
    if loss == "l2":
        return np.linalg.norm(diff, axis=2)
    return _robust_lossfun(diff, alpha=robust_alpha, scale=robust_scale).sum(axis=2)


def decimate_mesh(verts: np.ndarray, faces: np.ndarray, num_faces: int):
    """Weld duplicates, drop unreferenced verts, and decimate to ~num_faces.

    Returns (verts_d, faces_d, birth_idx) with birth_idx mapping each decimated
    vertex to an index of the original verts array.
    """
    import igl

    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    orig_idx = np.arange(v.shape[0])

    # weld duplicate vertices so edge collapses see a connected surface
    sv, svi, svj, sf = igl.remove_duplicate_vertices(v, f, epsilon=1e-7)
    v, f, orig_idx = sv, sf, orig_idx[svi]

    rv, rf, ri, rj = igl.remove_unreferenced(v, f)
    v, f, orig_idx = rv, rf, orig_idx[rj]

    if f.shape[0] > num_faces:
        u, g, j, i = igl.decimate(v, np.ascontiguousarray(f, dtype=np.int32), num_faces)
        v, f, orig_idx = u, g, orig_idx[i]
    return v, f.astype(np.int64), orig_idx


def orient_outward(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Consistently orient mesh faces outward, returning the re-oriented faces."""
    import igl

    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    if hasattr(igl, "orient_outward"):
        f, _ = igl.orient_outward(v, f, np.ones_like(f)[:, 0])
        return f
    # libigl >= 2.6 dropped orient_outward: orient consistently, then flip
    # globally if the signed volume says the normals point inward
    f, _ = igl.bfs_orient(f)
    f = np.ascontiguousarray(f, dtype=np.int32)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if np.einsum("ij,ij->", v0, np.cross(v1, v2)) < 0:
        f = np.ascontiguousarray(f[:, [0, 2, 1]])
    return f


def dedupe_point_map(point_map: np.ndarray, feature_difference: np.ndarray, axis: int = 0) -> np.ndarray:
    """Keep one (lowest feature-cost) pair per x vertex (axis=0) or y vertex (axis=1)."""
    cost = feature_difference[point_map[:, 0], point_map[:, 1]]
    point_map = point_map[np.lexsort((point_map[:, axis], cost))]
    _, idx = np.unique(point_map[:, axis], return_index=True)
    return point_map[idx, :]
