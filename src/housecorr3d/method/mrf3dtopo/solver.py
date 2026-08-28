# MRF3DTopo: "Fast Markov Random Field Optimisation for Topologically Noisy
# 3D Shape Matching" (Roetzer, Thunberg, Lähner & Bernard, CVPR 2026),
# https://github.com/paul0noah/sm-mrf
# pip install "git+ssh://git@github.com/paul0noah/sm-mrf.git"
from __future__ import annotations

import contextlib
import io
import os
import sys
from typing import Optional

import numpy as np

from housecorr3dv2.method.mesh_match_utils import orient_outward  # noqa: F401

# string -> sm_gco.COST_MODE enum name
COST_MODES = {
    "single_l2": "SINGLE_LABLE_SPACE_L2",
    "multi_l2": "MULTIPLE_LABLE_SPACE_L2",
    "multi_so3": "MULTIPLE_LABLE_SPACE_SO3",
    "multi_se3": "MULTIPLE_LABLE_SPACE_SE3",
    "geodist": "MULTIPLE_LABLE_SPACE_GEODIST",
    "geodist_max": "MULTIPLE_LABLE_SPACE_GEODIST_MAX",
    "l2dist": "MULTIPLE_LABLE_SPACE_L2DIST",
    "l2dist_max": "MULTIPLE_LABLE_SPACE_L2DIST_MAX",
    "geodist_so3": "MULTIPLE_LABLE_SPACE_GEODIST_SO3",
}


@contextlib.contextmanager
def _suppress_c_stdout():
    """sm_gco logs unconditionally via std::cout; silence it at the fd level."""
    try:
        stdout_fd = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        yield
        return
    saved_fd = os.dup(stdout_fd)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        sys.stdout.flush()
        os.dup2(devnull_fd, stdout_fd)
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved_fd, stdout_fd)
        os.close(devnull_fd)
        os.close(saved_fd)


def compute_mrf_matching(
    verts_x: np.ndarray,
    faces_x: np.ndarray,
    verts_y: np.ndarray,
    faces_y: np.ndarray,
    feature_difference: np.ndarray,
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
    verbose: bool = False,
) -> np.ndarray:
    """Geometrically consistent, topology-robust matching of mesh X onto mesh Y
    via a triangle-wise Markov Random Field (graph-cut / alpha-expansion).

    feature_difference: (n_x, n_y) per-vertex dissimilarities.

    Returns:
        point_map: (n_x, 2) int array [x_idx, y_idx] — one row per source
                   vertex when glue_solution=True (the default).
    """
    from sm_gco import GCOSM, COST_MODE, TriangleWiseOpts

    if cost_mode not in COST_MODES:
        raise ValueError(f"cost_mode must be one of {sorted(COST_MODES)}, got {cost_mode!r}")

    vx = np.asarray(verts_x, dtype=np.float64)
    fx = np.asarray(faces_x, dtype=np.int32)
    vy = np.asarray(verts_y, dtype=np.float64)
    fy = np.asarray(faces_y, dtype=np.int32)
    feature_difference = np.asarray(feature_difference, dtype=np.float64)

    fx = orient_outward(vx, fx)

    opts = TriangleWiseOpts()
    opts.cost_mode = getattr(COST_MODE, COST_MODES[cost_mode])
    opts.algorithm = algorithm
    opts.smooth_weight = smooth_weight
    opts.unary_weight = unary_weight
    opts.smooth_scale_before_robust = smooth_scale_before_robust
    opts.robust_cost = robust_cost
    opts.set_initial_lables = set_initial_lables
    opts.lable_space_cycle_size = lable_space_cycle_size
    opts.lable_space_angle_thres = lable_space_angle_thres
    opts.lable_space_degenerate = lable_space_degenerate
    opts.same_label_cost = same_label_cost
    opts.label_order = label_order
    opts.glue_solution = glue_solution

    ctx = contextlib.nullcontext() if verbose else _suppress_c_stdout()
    with ctx:
        smgco = GCOSM(vx, fx, vy, fy, feature_difference)
        if max_iter is not None:
            smgco.set_max_iter(max_iter)
        _optime, point_map, _tri_tri, _raw_p2p, _raw_tri_tri = smgco.triangle_wise(opts)

    return point_map  # (n_x, 2) [src_idx, trgt_idx]
