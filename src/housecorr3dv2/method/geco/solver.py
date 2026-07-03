# GeCo: "Fast Globally Optimal and Geometrically Consistent 3D Shape Matching"
# (Roetzer & Bernard, ICCV 2025), https://github.com/paul0noah/geco
# pip install gurobipy libigl "git+https://github.com/paul0noah/GeCo"
from __future__ import annotations

from typing import Optional

import numpy as np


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


def feature_difference_matrix(
    feat_x: np.ndarray,
    feat_y: np.ndarray,
    loss: str = "robust",
    robust_alpha: float = 2.0,
    robust_scale: float = 0.3,
) -> np.ndarray:
    """(n_x, n_y) per-vertex feature dissimilarities between two meshes."""
    assert loss in ("robust", "l2")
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


def _solve_gurobi(E, A, RHS, lp_relax, time_limit, gurobi_params, verbose):
    import gurobipy as gp
    from gurobipy import GRB

    env = gp.Env(empty=True)
    if not verbose:
        env.setParam("OutputFlag", 0)
    env.start()
    m = gp.Model("GECO", env=env)
    if lp_relax:
        x = m.addMVar(shape=E.shape[0], vtype=GRB.CONTINUOUS, name="x")
        m.addConstr(x >= 0, name="cx0")
        m.addConstr(x <= 1, name="cx1")
    else:
        x = m.addMVar(shape=E.shape[0], vtype=GRB.BINARY, name="x")
    m.setObjective(E.transpose() @ x, GRB.MINIMIZE)
    m.addConstr(A @ x == RHS, name="c")
    m.setParam("TimeLimit", time_limit)
    m.setParam("Crossover", 4)  # vertex solution for the LP relaxation
    for k, v in (gurobi_params or {}).items():
        m.setParam(k, v)
    m.optimize()
    if m.SolCount == 0:
        raise RuntimeError(f"GeCo gurobi optimisation found no solution (status {m.Status}).")
    return x.X


def _solve_highs(E, A, RHS, lp_relax, time_limit, verbose):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, linprog, milp

    c = np.asarray(E, dtype=np.float64).flatten()
    if lp_relax:
        res = linprog(
            c,
            A_eq=A,
            b_eq=RHS,
            bounds=(0, 1),
            method="highs",
            options={"time_limit": time_limit, "disp": verbose},
        )
    else:
        res = milp(
            c=c,
            constraints=LinearConstraint(A, RHS, RHS),
            bounds=Bounds(0, 1),
            integrality=np.ones_like(c),
            options={"time_limit": time_limit, "disp": verbose},
        )
    if res.x is None:
        raise RuntimeError(f"GeCo HiGHS optimisation found no solution ({res.message}).")
    return res.x


def compute_geco_matching(
    verts_x: np.ndarray,
    faces_x: np.ndarray,
    verts_y: np.ndarray,
    faces_y: np.ndarray,
    feature_difference: np.ndarray,
    lp_relax: bool = True,
    resolve_coupling: bool = True,
    max_depth: int = 2,
    time_limit: float = 3600.0,
    solver: str = "highs",
    gurobi_params: Optional[dict] = None,
    verbose: bool = False,
) -> np.ndarray:
    """Geometrically consistent matching of mesh X onto mesh Y via GeCo.

    feature_difference: (n_x, n_y) per-vertex dissimilarities.
    solver: "gurobi" (reference, needs a license for non-trivial model sizes) or
            "highs" (scipy's open-source LP/MILP solver). gurobi falls back to
            highs when the license rejects the model.

    Returns:
        point_map: (M, 2) int array of unique [x_idx, y_idx] pairs (a vertex may
                   appear in several pairs; see dedupe_point_map).
    """
    import igl
    import scipy.sparse as sp
    from geco import product_graph_generator, get_surface_cycles

    assert solver in ("gurobi", "highs")

    vx = np.asarray(verts_x, dtype=np.float64)
    fx = np.asarray(faces_x, dtype=np.int32)
    vy = np.asarray(verts_y, dtype=np.float64)
    fy = np.asarray(faces_y, dtype=np.int32)
    feature_difference = np.asarray(feature_difference, dtype=np.float64)

    # product graph: surface cycles on X, (bidirectional) edges on Y
    if hasattr(igl, "orient_outward"):
        fx, _ = igl.orient_outward(vx, fx, np.ones_like(fx)[:, 0])
    else:
        # libigl >= 2.6 dropped orient_outward: orient consistently, then flip
        # globally if the signed volume says the normals point inward
        fx, _ = igl.bfs_orient(fx)
        fx = np.ascontiguousarray(fx, dtype=np.int32)
        v0, v1, v2 = vx[fx[:, 0]], vx[fx[:, 1]], vx[fx[:, 2]]
        if np.einsum("ij,ij->", v0, np.cross(v1, v2)) < 0:
            fx = np.ascontiguousarray(fx[:, [0, 2, 1]])
    ey = igl.edges(fy)
    ey = np.row_stack((ey, ey[:, [1, 0]]))
    ex = get_surface_cycles(fx)
    pg = product_graph_generator(vy, ey, vx, ex, feature_difference.T)
    pg.set_resolve_coupling(resolve_coupling)
    pg.set_max_depth(max_depth)
    pg.generate()
    product_space = pg.get_product_space()
    E = pg.get_cost_vector()
    I, J, V = pg.get_constraint_matrix_vectors()
    RHS = pg.get_rhs().flatten()

    # ILP / LP relaxation:  min E^T x  s.t.  A x = RHS,  x in [0,1] (or binary)
    A = sp.csr_matrix((V.flatten(), (I.flatten(), J.flatten())), shape=(RHS.shape[0], E.shape[0]))
    if solver == "gurobi":
        try:
            result_vec = _solve_gurobi(E, A, RHS, lp_relax, time_limit, gurobi_params, verbose)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning(
                f"GeCo gurobi solve failed ({exc}); falling back to scipy HiGHS."
            )
            result_vec = _solve_highs(E, A, RHS, lp_relax, time_limit, verbose)
    else:
        result_vec = _solve_highs(E, A, RHS, lp_relax, time_limit, verbose)

    # point map is [indices_in_x, corresponding_indices_in_y]
    return np.unique(product_space[result_vec > 0.5, :-1][:, [0, 2]], axis=0)


def dedupe_point_map(point_map: np.ndarray, feature_difference: np.ndarray, axis: int = 0) -> np.ndarray:
    """Keep one (lowest feature-cost) pair per x vertex (axis=0) or y vertex (axis=1)."""
    cost = feature_difference[point_map[:, 0], point_map[:, 1]]
    point_map = point_map[np.lexsort((point_map[:, axis], cost))]
    _, idx = np.unique(point_map[:, axis], return_index=True)
    return point_map[idx, :]
