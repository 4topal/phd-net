"""Where the model looks: CAM against face centre, border and masks, and the gradient share of its two streams."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from phdnet.xai.agreement import FLAT_MAP, dice, iou, pearson
from phdnet.xai.anatomy import energy_share, region_mask
from phdnet.xai.cam import is_flat
from phdnet.xai.context import ANALYSES, NO_FREQUENCY, NO_FUSION, NO_MASK_HEAD, SampleAnalysis, SampleContext
from phdnet.xai.values import Undefined

_CAM_KEYS = ("central_face_frac", "border_energy_frac")
_PREDICTED_KEYS = ("mask_cam_pearson", "mask_cam_iou_0.5", "mask_cam_dice_0.5")
_GT_CAM_KEYS = ("inside_gt_mask_frac", "pointing_acc_exact", "pointing_acc_dilated_3px", "cam_gt_iou_0.5")


def central_fraction(cam: np.ndarray) -> float | Undefined:
    return energy_share(cam, region_mask("central_face", cam.shape))


def border_fraction(cam: np.ndarray) -> float | Undefined:
    central = central_fraction(cam)
    return central if isinstance(central, Undefined) else 1.0 - central


def cam_alignment(cam: np.ndarray, predicted: np.ndarray | None, gt: np.ndarray) -> dict[str, Any]:
    """``predicted`` is the mask probability (None without a mask head); ``gt`` is empty for real faces."""
    out: dict[str, Any] = {"central_face_frac": central_fraction(cam), "border_energy_frac": border_fraction(cam)}
    flat = is_flat(cam)
    manipulated = float(gt.max()) > 0.5
    truth = gt >= 0.5

    if predicted is None:
        out.update(dict.fromkeys((*_PREDICTED_KEYS, "pred_mask_area", "pred_gt_iou", "pred_gt_dice"), Undefined(NO_MASK_HEAD)))
    else:
        binary = predicted >= 0.5
        if flat:
            out.update(dict.fromkeys(_PREDICTED_KEYS, Undefined(FLAT_MAP)))
        else:
            out["mask_cam_pearson"] = pearson(cam, predicted)
            out["mask_cam_iou_0.5"] = iou(cam >= 0.5, binary)
            out["mask_cam_dice_0.5"] = dice(cam >= 0.5, binary)
        # Mask quality exists only against a real manipulation; on a real face the area is the false alarm.
        out["pred_mask_area"] = float(binary.mean())
        absent = Undefined("no ground-truth manipulation mask")
        out["pred_gt_iou"] = iou(binary, truth) if manipulated else absent
        out["pred_gt_dice"] = dice(binary, truth) if manipulated else absent

    if not manipulated or flat:
        reason = "no ground-truth manipulation mask" if not manipulated else FLAT_MAP
        out.update(dict.fromkeys(_GT_CAM_KEYS, Undefined(reason)))
        return out
    y, x = np.unravel_index(int(np.argmax(cam)), cam.shape)
    dilated = cv2.dilate(truth.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
    out["inside_gt_mask_frac"] = energy_share(cam, truth)
    out["pointing_acc_exact"] = 1.0 if truth[y, x] else 0.0
    out["pointing_acc_dilated_3px"] = 1.0 if dilated[y, x] else 0.0
    out["cam_gt_iou_0.5"] = iou(cam >= 0.5, truth)
    return out


@ANALYSES.register("alignment")
class Alignment(SampleAnalysis):
    kind: Literal["alignment"] = "alignment"

    def __call__(self, context: SampleContext) -> dict[str, Any]:
        return cam_alignment(context.cam, context.clean.mask_prob, context.gt_mask)


@ANALYSES.register("phda")
class GradientShares(SampleAnalysis):
    """Share of the squared logit gradient on the spatial and frequency inputs of the last fusion block."""

    kind: Literal["phda"] = "phda"

    def unavailable(self, parts):
        if not parts.fusion:
            return NO_FUSION
        return NO_FREQUENCY if parts.frequency is None else None

    def __call__(self, context: SampleContext) -> dict[str, Any]:
        share = context.clean.share
        if share.spatial is None:
            return dict.fromkeys(("spatial_share", "freq_share"), Undefined("the gradient is zero"))
        return {"spatial_share": share.spatial, "freq_share": 1.0 - share.spatial}
