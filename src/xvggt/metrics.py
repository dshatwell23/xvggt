"""Public camera, dense map, and corrected relative pose metrics."""

import numpy as np
import torch
from torch import Tensor

from .datasets import EvaluationSample
from .geometry import SquareSatelliteCrop, analytical_geo_transform
from .model._vggt.utils.pose_enc import pose_encoding_to_extri_intri
from .model.network import XVGGTOutput
from .model.projection import GeoTransform, project_to_satellite


POSE_THRESHOLDS_DEG = (5, 10, 15, 30)
MIN_TRANSLATION_BASELINE_M = 0.01


def _mean(values: Tensor) -> float | None:
    return float(values.mean()) if values.numel() else None


def _inside_crop(uv: Tensor) -> Tensor:
    return ((uv >= 0) & (uv <= 1)).all(dim=-1)


def dense_map_metrics(predicted_uv: Tensor, target_uv: Tensor, span_m: float) -> dict:
    """Score valid-depth target points inside the legacy UV pixel-centre bounds."""
    if predicted_uv.shape != target_uv.shape or not torch.isfinite(target_uv).all():
        raise ValueError("Invalid dense target projections or incompatible predicted shape.")
    inside = _inside_crop(target_uv)
    predicted = predicted_uv[inside]
    if not torch.isfinite(predicted).all():
        raise ValueError("Non-finite dense predictions at eligible pixels.")
    errors_m = (predicted - target_uv[inside]).norm(dim=-1) * span_m
    return {
        "dense_georegistration_m_mean": _mean(errors_m),
        "dense_valid_depth_count": inside.numel(),
        "dense_eligible_pixel_count": predicted.shape[0],
        "dense_prediction_outside_count": int((~_inside_crop(predicted)).sum()),
    }


def _camera_centres(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    return -(r.transpose(0, 2, 1) @ t)[..., 0]


def relative_pose_metrics(predicted: np.ndarray, target: np.ndarray, annotated_camera_xy_m: np.ndarray) -> dict:
    """Align centres by a proper Sim(3), then score relative OpenCV poses in i < j order."""
    predicted, target = np.asarray(predicted, dtype=np.float64), np.asarray(target, dtype=np.float64)
    annotated = np.asarray(annotated_camera_xy_m, dtype=np.float64)
    count = len(target)
    if count < 2 or predicted.shape != (count, 3, 4) or target.shape != predicted.shape or annotated.shape != (count, 2):
        raise ValueError("Relative pose metrics need matching poses and map annotations for at least two views.")
    if not all(np.isfinite(values).all() for values in (predicted, target, annotated)):
        raise ValueError("Relative pose metrics need finite poses and map annotations.")

    pred_r, gt_r = predicted[..., :3], target[..., :3]
    pred_centres = _camera_centres(pred_r, predicted[..., 3:4])
    gt_centres = _camera_centres(gt_r, target[..., 3:4])
    pred_offsets = pred_centres - pred_centres.mean(axis=0)
    gt_offsets = gt_centres - gt_centres.mean(axis=0)
    u, singular, vh = np.linalg.svd(gt_offsets.T @ pred_offsets / count)
    correction = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vh))])
    rotation = (u * correction) @ vh
    variance = np.square(pred_offsets).sum(axis=-1).mean()
    scale = (singular * correction).sum() / max(variance, 1e-8)
    aligned_offsets = scale * (pred_offsets @ rotation.T)
    aligned_r = pred_r @ rotation.T

    i, j = np.triu_indices(count, k=1)
    pred_rel_r = aligned_r[j] @ aligned_r[i].transpose(0, 2, 1)
    gt_rel_r = gt_r[j] @ gt_r[i].transpose(0, 2, 1)
    rotation_cos = ((pred_rel_r * gt_rel_r).sum(axis=(1, 2)) - 1) / 2
    rotation_error = np.degrees(np.arccos(np.clip(rotation_cos, -1, 1)))

    eligible = np.linalg.norm(annotated[j] - annotated[i], axis=-1) >= MIN_TRANSLATION_BASELINE_M
    start, end = i[eligible], j[eligible]
    pred_direction = (aligned_r[end] @ (aligned_offsets[start] - aligned_offsets[end])[..., None])[..., 0]
    gt_direction = (gt_r[end] @ (gt_offsets[start] - gt_offsets[end])[..., None])[..., 0]
    pred_len = np.linalg.norm(pred_direction, axis=-1)
    gt_len = np.linalg.norm(gt_direction, axis=-1)
    if (gt_len <= 1e-12).any():
        raise ValueError("An eligible annotated baseline has zero displacement in the metric poses.")
    # A collapsed predicted baseline contributes 180 degrees. Preserve the sign of the dot product.
    translation_cos = np.divide(
        (pred_direction * gt_direction).sum(axis=-1), pred_len * gt_len,
        out=np.full_like(gt_len, -1.0), where=pred_len > 1e-12,
    )
    translation_error = np.degrees(np.arccos(np.clip(translation_cos, -1, 1)))
    metrics = {
        "reconstruction_ate_rmse_m": float(np.sqrt(np.square(aligned_offsets - gt_offsets).sum(axis=-1).mean())),
        "relative_rotation_deg_mean": float(rotation_error.mean()),
        "relative_translation_deg_mean": float(translation_error.mean()) if len(translation_error) else None,
        "relative_rotation_pair_count": len(i),
        "relative_translation_pair_count": len(start),
        "relative_translation_excluded_pair_count": len(i) - len(start),
        "reconstruction_rotation_only_count": int(len(start) == 0),
    }
    return {**metrics, **_relative_pose_auc(rotation_error, translation_error)}


def _relative_pose_auc(rotation_error: np.ndarray, translation_error: np.ndarray) -> dict:
    cuts = np.asarray(POSE_THRESHOLDS_DEG)
    rotation = (rotation_error[:, None] <= cuts).mean(axis=0)
    curves = {"rra": rotation, "joint": rotation, "rta": None}
    if translation_error.size:
        translation = (translation_error[:, None] <= cuts).mean(axis=0)
        curves.update(rta=translation, joint=np.minimum(rotation, translation))
    results = {}
    for name, accuracy in curves.items():
        values = [None] * len(cuts)
        if accuracy is not None:
            previous = np.r_[0.0, accuracy[:-1]]
            # The XView3R prefix convention integrates from accuracy zero at threshold zero.
            values = (np.cumsum((previous + accuracy) * np.diff(np.r_[0, cuts]) / 2.0) / cuts).tolist()
        results.update({f"{name}_auc@{cut}": value for cut, value in zip(cuts, values, strict=True)})
    return results


def score_episode(output: XVGGTOutput, sample: EvaluationSample, crop: SquareSatelliteCrop) -> dict:
    """Score one scene with no model autocast in the target construction or metrics."""
    device = output.camera_uv.device
    gt_poses = sample.world_to_camera_m.to(device)
    camera_xy_m = sample.annotated_camera_xy_m.to(device)
    pred_poses, _ = pose_encoding_to_extri_intri(output.camera_pose.float(), build_intrinsics=False)
    span_m = crop.legacy_uv_span_m
    pred_camera_uv = output.camera_uv.float()
    if not torch.isfinite(pred_camera_uv).all():
        raise ValueError("Non-finite camera projections.")
    camera_errors_m = ((pred_camera_uv - 0.5) * span_m - camera_xy_m).norm(dim=-1)

    mask = sample.depth_valid.to(device)
    world = sample.world_points_m.to(device)[mask]  # [N,3], all valid depth pixels in view order
    predicted_uv = output.point_uv[mask].float()
    target_uv = world[:, :2]  # Empty if the scene has no valid depth pixels.
    if len(world):
        reference = gt_poses[0, 0]
        camera0_points = world @ reference[:, :3].T + reference[:, 3]
        radius_m = camera0_points.norm(dim=-1).mean().reshape(1)
        geo_target = analytical_geo_transform(gt_poses, camera_xy_m, radius_m, span_m)
        target_uv = project_to_satellite(camera0_points[None] / radius_m, geo_target)[0]
    dense = dense_map_metrics(predicted_uv, target_uv, span_m)

    # Direction projection uses the predicted axes with unit scale and zero translation.
    geo = output.geo_transform
    axes = GeoTransform(geo.gravity.float(), geo.yaw.float(), torch.zeros_like(geo.log_scale, dtype=torch.float32),
                        torch.zeros_like(geo.translation, dtype=torch.float32))
    predicted_dirs = project_to_satellite(pred_poses[..., 2, :3], axes)
    target_dirs = gt_poses[..., 2, :2]  # Camera-forward ray in the ENU plane.
    if not torch.isfinite(predicted_dirs).all():
        raise ValueError("Non-finite projected camera directions.")
    valid_heading = (predicted_dirs.norm(dim=-1) > 1e-6) & (target_dirs.norm(dim=-1) > 1e-6)
    a, b = predicted_dirs[valid_heading], target_dirs[valid_heading]
    cross = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).abs()
    angles_deg = torch.rad2deg(torch.atan2(cross, (a * b).sum(dim=-1)))

    gt_centres = -(gt_poses[..., :3].transpose(-1, -2) @ gt_poses[..., 3:4])[..., 0]
    offsets_m = gt_centres[:, :, :2] - gt_centres[:, :1, :2]
    camera_anchor_offsets = camera_xy_m - offsets_m
    target_camera_residuals = (camera_anchor_offsets - camera_anchor_offsets.mean(dim=1, keepdim=True)).norm(dim=-1)
    return {
        "camera_localization_m_mean": _mean(camera_errors_m),
        "camera_heading_deg_mean": _mean(angles_deg),
        "camera_count": pred_camera_uv.shape[1],
        "camera_heading_count": angles_deg.numel(),
        "camera_heading_undefined_count": valid_heading.numel() - angles_deg.numel(),
        "analytical_camera_residual_m_mean": _mean(target_camera_residuals),
        **dense,
        **relative_pose_metrics(pred_poses[0].cpu().numpy(), gt_poses[0].cpu().numpy(), camera_xy_m[0].cpu().numpy()),
    }
