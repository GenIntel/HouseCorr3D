from __future__ import annotations

import logging
from types import SimpleNamespace

from housecorr3dv2.method.method import Method, register_method

logger = logging.getLogger(__name__)


@register_method("GenPose2Method")
class GenPose2Method(Method):
    """Predicts per-frame object poses with GenPose2 for a frame-object pair.

    Runs the GenPose2 model (``o3b.model.obj_pose.genpose2``) on each side of an
    ObjectPairBatch (src = query, trgt = target) and writes the predicted metric
    poses into ``src_pred_cam_tform4x4_obj`` / ``trgt_pred_cam_tform4x4_obj`` so a
    downstream task (e.g. CamCrsp3DNNTask) can use them.

    Requires the batch to carry the frame inputs (rgb, depth, depth_mask,
    fo_mask, cam_intr4x4) for each side — i.e. a frame-object-pair dataset.
    """

    # frame-input attributes the GenPose2 model consumes, per side
    _INPUTS = ("rgb", "depth", "depth_mask", "fo_mask", "cam_intr4x4")

    def __init__(self, genpose2_fpath: str | None = None, **kwargs):
        from o3b.model.obj_pose.genpose2.model import GenPose2

        model_keys = ("score_model_fname", "energy_model_fname", "scale_model_fname",
                      "img_size", "n_pts", "depth_max", "depth_normalize",
                      "tracking", "tracking_T0", "ckpt_url",
                      "cam_tform4x4_cam_raw", "obj_tform4x4")
        model_kwargs = {k: kwargs[k] for k in model_keys if k in kwargs}
        self.model = GenPose2(genpose2_fpath=genpose2_fpath, **model_kwargs)

    def _predict_side(self, batch, side: str):
        inputs = {name: getattr(batch, f"{side}_{name}", None) for name in self._INPUTS}
        if inputs["cam_intr4x4"] is None or inputs["rgb"] is None:
            logger.warning(f"GenPose2Method: missing frame inputs for '{side}'; skipping.")
            return
        frames = SimpleNamespace(**inputs)
        _, frames = self.model.forward(frames_gt=frames, frames_pred=None)
        # Use the NCDS pose (cam←ncds, embeds the predicted 1D size) so the
        # predicted relative transform is size-consistent with the GT/oracle,
        # which CamCrsp3DNNTask evaluates via cam_tform4x4_obj_ncds.
        setattr(batch, f"{side}_pred_cam_tform4x4_obj", frames.cam_tform4x4_obj_ncds)
        setattr(batch, f"{side}_pred_obj_size3d", frames.obj_size3d)

    def forward(self, batch):
        self._predict_side(batch, "src")
        self._predict_side(batch, "trgt")
        return batch
