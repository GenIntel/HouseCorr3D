# GeCo: "Fast Globally Optimal and Geometrically Consistent 3D Shape Matching"
# (Roetzer & Bernard, ICCV 2025), https://github.com/paul0noah/geco
# pip install gurobipy libigl "git+https://github.com/paul0noah/GeCo"
from __future__ import annotations

from typing import Optional

import numpy as np

from housecorr3dv2.method.mesh_match_utils import (  # noqa: F401
    decimate_mesh,
    dedupe_point_map,
    feature_difference_matrix,
    orient_outward,
)


def _solve_gurobi(
    E, A, RHS, lp_relax, time_limit, gurobi_params, gurobi_env_params, license_file, verbose
):
    import os

    import gurobipy as gp
    from gurobipy import GRB

    if license_file:
        # picked up by gurobipy when the Env starts; a plain gurobi.lic file
        os.environ["GRB_LICENSE_FILE"] = license_file

    env = gp.Env(empty=True)
    # WLS / cloud credentials (WLSACCESSID, WLSSECRET, LICENSEID) or any other
    # env-level param must be set before start()
    for k, v in (gurobi_env_params or {}).items():
        env.setParam(k, v)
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
    gurobi_env_params: Optional[dict] = None,
    gurobi_license_file: Optional[str] = None,
    verbose: bool = False,
) -> np.ndarray:
    """Geometrically consistent matching of mesh X onto mesh Y via GeCo.

    feature_difference: (n_x, n_y) per-vertex dissimilarities.
    solver: "gurobi" (reference, needs a license for non-trivial model sizes) or
            "highs" (scipy's open-source LP/MILP solver). gurobi falls back to
            highs when the license rejects the model.
    gurobi_env_params: WLS/cloud credentials (WLSACCESSID, WLSSECRET, LICENSEID)
            or other environment-level params, applied before the gurobi
            environment starts.
    gurobi_license_file: path to a gurobi.lic file; sets GRB_LICENSE_FILE.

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
    fx = orient_outward(vx, fx)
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
            result_vec = _solve_gurobi(
                E, A, RHS, lp_relax, time_limit,
                gurobi_params, gurobi_env_params, gurobi_license_file, verbose,
            )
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
