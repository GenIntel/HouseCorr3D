from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Optional

from housecorr3dv2.method.method import Method, register_method

logger = logging.getLogger(__name__)

# frame-level attributes forwarded per side for pair batches
_FRAME_INPUTS = ("rgb", "depth", "depth_mask", "fo_mask", "cam_intr4x4")


@register_method("DefaultMethod")
class DefaultMethod(Method):
    """Identity method, optionally wrapping an OD3D_Model.

    When ``model`` is provided in the config it is built via
    ``OD3D_Model.create_from_config_or_name`` and used in the forward pass.
    ``model`` may either fully specify the model (``class_name: ...``) or
    reference a named base config to load from ``configs/model/`` and override
    (``model_name: genpose2``, plus any keys to override on top of it).
    If the batch is a pair batch (has ``src_rgb`` / ``trgt_rgb``) the model is
    applied to each side independently; otherwise it is called directly on the
    batch.
    """

    def __init__(self, model: Optional[dict] = None, **kwargs):
        self.model = None
        if model is not None:
            from o3b.model.model import OD3D_Model
            self.model = OD3D_Model.create_from_config_or_name(model)
            self.model.eval()

    def _is_pair_batch(self, batch) -> bool:
        return any(getattr(batch, f"src_{inp}", None) is not None for inp in _FRAME_INPUTS)

    def _forward_side(self, batch, side: str) -> None:
        inputs = {name: getattr(batch, f"{side}_{name}", None) for name in _FRAME_INPUTS}
        if inputs.get("cam_intr4x4") is None or inputs.get("rgb") is None:
            logger.warning(f"DefaultMethod: missing frame inputs for '{side}'; skipping.")
            return
        frames = SimpleNamespace(**inputs)
        _, frames = self.model.forward(frames_gt=frames, frames_pred=None)
        setattr(batch, f"{side}_pred_cam_tform4x4_obj", frames.cam_tform4x4_obj_ncds)
        setattr(batch, f"{side}_pred_obj_size3d", frames.obj_size3d)

    def forward(self, batch, return_qualit: bool = False):
        if self.model is None:
            return batch
        if self._is_pair_batch(batch):
            self._forward_side(batch, "src")
            self._forward_side(batch, "trgt")
        else:
            batch = self.model(batch)
        return batch
