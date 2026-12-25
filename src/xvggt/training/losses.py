"""X-VGGT v1 and v2 objectives using analytical georeferencing labels."""

# The VGGT reconstruction terms are adapted from the Meta Platforms, Inc. training
# objective. See ../model/_vggt/LICENSE.txt.

from typing import TYPE_CHECKING

import torch
from torch import Tensor
import torch.nn.functional as F

from ..model._vggt.utils.pose_enc import extri_intri_to_pose_encoding
from ..model.network import XVGGTOutput


if TYPE_CHECKING:
    from ..training_data import TrainingBatch


def compute_training_losses(predictions: XVGGTOutput, batch: "TrainingBatch") -> dict[str, Tensor]:
    """Return the scalar objective and loss components for an already prepared batch.

    Pass the model output and its matching v1 or v2 training batch.
    The loss reductions and pose targets use FP32 even during mixed-precision training.
    """
    v2 = predictions.version == "v2"
    if v2 != (batch.satellite_gsd is not None):
        raise ValueError("Model and training batch versions must match.")
    with torch.autocast(batch.ground.device.type, enabled=False):
        valid = batch.depth_valid & batch.content_valid
        translation, rotation, fov = _camera_terms(predictions, batch, valid)
        camera = translation + rotation + 0.5 * fov
        point_terms = _scene_point_terms if v2 else _point_terms
        confidence, distance, normals = point_terms(predictions, batch.points_camera0, valid)
        point = confidence + distance + normals

        alignment = (_v2_alignment if v2 else _v1_alignment)(predictions, batch, valid & batch.dense_target_valid)
        objective = 5 * camera + point + alignment["loss_alignment"]

    if not torch.isfinite(torch.stack((camera, point, *alignment.values(), objective))).all():
        raise FloatingPointError("Non-finite X-VGGT loss. Check the predictions and training targets.")
    return {
        "objective": objective,
        **alignment,
        "loss_camera": camera,
        "loss_camera_translation": translation,
        "loss_camera_rotation": rotation,
        "loss_camera_fov": fov,
        "loss_point": point,
        "loss_point_confidence": confidence,
        "loss_point_distance": distance,
        "loss_point_normals": normals,
    }


def _v1_alignment(predictions: XVGGTOutput, batch: "TrainingBatch", mask: Tensor) -> dict[str, Tensor]:
    gravity, yaw, log_scale, offset = _transform_terms(predictions, batch.geo_parameters)
    transform = (gravity + yaw + log_scale + offset).clamp(max=100)
    predicted_uv = predictions.point_uv[mask].float()
    if len(predicted_uv) >= 100:
        dense = _bounded((predicted_uv - batch.dense_target_uv[mask].float()).abs().mean())
    else:
        dense = predicted_uv[:0].sum()
    camera_uv = _bounded((predictions.camera_uv.float() - batch.annotated_camera_uv.float()).abs().sum(dim=-1).mean())
    return {
        "loss_alignment": (transform + dense + camera_uv).clamp(max=100),
        "loss_transform": transform,
        "loss_transform_gravity": gravity,
        "loss_transform_yaw": yaw,
        "loss_transform_log_scale": log_scale,
        "loss_transform_translation": offset,
        "loss_dense_uv": dense,
        "loss_camera_uv": camera_uv,
    }


def _v2_alignment(predictions: XVGGTOutput, batch: "TrainingBatch", mask: Tensor) -> dict[str, Tensor]:
    """Supervise the final alignment, separating global offset from trajectory shape."""
    transform = predictions.geo_transform
    target = batch.geo_parameters.float()
    cosine = (transform.gravity.float() * target[:, :3]).sum(dim=-1)
    gravity = (1 - cosine.clamp(-1, 1)).mean()
    log_scale = (transform.log_scale.float() - target[:, 5:6]).abs().mean()

    # UV spans W-1 pixel intervals. Normalize map errors by the full W-pixel crop.
    width = batch.satellite.shape[-1]
    factor = (width - 1) / width
    error = (predictions.camera_uv.float() - batch.annotated_camera_uv.float()) * factor
    centroid = error.mean(dim=1).abs().sum(dim=-1).mean()
    views = error.shape[1]
    i, j = torch.triu_indices(views, views, offset=1, device=error.device)
    relative = (error[:, i] - error[:, j]).abs().sum(dim=-1).mean() if views > 1 else centroid * 0
    dense_error = predictions.point_uv[mask].float() - batch.dense_target_uv[mask].float()
    dense = dense_error.abs().sum() / max(1, dense_error.numel()) * factor
    return {
        "loss_alignment": centroid + relative + dense + gravity + 5 * log_scale,
        "loss_transform_gravity": gravity,
        "loss_transform_log_scale": log_scale,
        "loss_dense_uv": dense,
        "loss_camera_uv": centroid + relative,
        "loss_camera_centroid": centroid,
        "loss_camera_relative": relative,
    }


def _stage_average(stages: list[Tensor]) -> Tensor:
    return sum(0.6 ** (len(stages) - index - 1) * stage for index, stage in enumerate(stages)) / len(stages)


def _bounded(loss: Tensor) -> Tensor:
    # Preserve the legacy cap on finite errors and let the objective report non-finite values.
    return torch.where(loss.isfinite(), loss.clamp(-100, 100), loss)


def _camera_terms(predictions: XVGGTOutput, batch: "TrainingBatch", valid: Tensor) -> Tensor:
    v2 = predictions.version == "v2"
    eligible = valid.sum(dim=(-1, -2)) > 100
    if not v2:
        # The historical recipe gates the entire scene on its first view.
        eligible = eligible[:, 0]
    target = extri_intri_to_pose_encoding(
        batch.camera_poses.float(), batch.intrinsics.float(), batch.ground.shape[-2:],
    )[eligible]
    stages = []
    for prediction in predictions.camera_pose_stages:
        error = (prediction[eligible].float() - target).abs()
        if not v2:
            error = _bounded(error)
        error = error.reshape(-1, 9)
        means = error.sum(dim=0) / max(len(error), 1)
        stages.append(torch.stack([part.mean() for part in means.split((3, 4, 2))]))
    return _stage_average(stages)


def _transform_terms(predictions: XVGGTOutput, parameters: Tensor) -> Tensor:
    gravity, yaw, log_scale, offset = parameters.float().split((3, 2, 1, 2), dim=-1)
    stages = [torch.stack((
        (1 - F.cosine_similarity(stage.gravity.float(), gravity)).mean(),
        (1 - F.cosine_similarity(stage.yaw.float(), yaw)).mean(),
        (stage.log_scale.float() - log_scale).abs().mean(),
        (stage.translation.float() - offset).abs().mean(),
    )) for stage in predictions.geo_stages]
    return _bounded(_stage_average(stages))


def _point_terms(predictions: XVGGTOutput, target: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    points = predictions.world_points.float()  # [B,V,H,W,3]
    selected = points[valid]
    confidence = predictions.point_confidence[valid].float()
    if len(selected) < 100:
        zero = selected[:0].sum() + confidence[:0].sum()
        return zero, zero, zero

    distance = _bounded((selected - target[valid].float()).norm(dim=-1))
    weighted = _bounded(distance * confidence - 0.2 * confidence.log())
    if not (distance.isfinite() & weighted.isfinite()).all():
        raise FloatingPointError("Non-finite VGGT point error or confidence on a supervised pixel.")
    return _trimmed_mean(weighted), _trimmed_mean(distance), _normal_loss(points, target.float(), valid)


def _scene_point_terms(predictions: XVGGTOutput, target: Tensor, valid: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Trim the worst 2% within each scene, then weight supervised scenes equally."""
    points = predictions.world_points.float()
    confidence = predictions.point_confidence.float()
    terms = []
    for pred, gt, conf, mask in zip(points, target.float(), confidence, valid, strict=True):
        selected = pred[mask]
        if len(selected) < 100:
            continue
        distance = (selected - gt[mask]).norm(dim=-1)
        weights = conf[mask].clamp_min(1e-8)
        weighted = distance * weights - 0.2 * weights.log()
        normals = _normal_loss(pred[None], gt[None], mask[None], interior=True)
        terms.append(torch.stack((_scene_trimmed_mean(weighted), _scene_trimmed_mean(distance), normals)))
    if not terms:
        zero = points[:0].sum() + confidence[:0].sum()
        return zero, zero, zero
    return torch.stack(terms).mean(dim=0).unbind()


def _scene_trimmed_mean(values: Tensor) -> Tensor:
    threshold = torch.quantile(values.detach(), 0.98)
    return values[values <= threshold].mean()


def _trimmed_mean(error: Tensor) -> Tensor:
    count = error.numel()
    if count > 1000:
        threshold = error.detach().kthvalue(round(0.98 * (count - 1)) + 1).values
        trimmed = error[error < threshold]
        if trimmed.numel() > 1000:
            return trimmed.mean()
    return error.mean()


def _quad_corners(grid: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return aligned views of each 2x2 window's corners in clockwise order."""
    return grid[:, :, :-1, :-1], grid[:, :, :-1, 1:], grid[:, :, 1:, 1:], grid[:, :, 1:, :-1]


def _triangle_normals(corners: tuple[Tensor, ...], corner: int, index: tuple[Tensor, ...], eps: float) -> Tensor:
    centre = corners[corner][index]
    previous = corners[corner - 1][index] - centre
    following = corners[(corner + 1) % 4][index] - centre
    return F.normalize(torch.cross(previous, following, dim=-1), dim=-1, eps=eps)


def _normal_loss(points: Tensor, target: Tensor, valid: Tensor, *, interior: bool = False) -> Tensor:
    """Evaluate 4 oriented triangles per location on spatial grids within each view."""
    eps = 1e-6 if interior else 1e-8
    total = points.new_zeros(())
    for step in (1, 2, 4):
        pred_corners = _quad_corners(points[:, :, ::step, ::step])
        gt_corners = _quad_corners(target[:, :, ::step, ::step])
        masks = _quad_corners(valid[:, :, ::step, ::step])
        error_sum, count = points.new_zeros(()), 0
        for corner in range(4):
            mask = masks[corner] & masks[corner - 1] & masks[(corner + 1) % 4]
            if interior:
                # In v2 the centre needs neighbours on all four sides of the raster.
                mask[..., 0 if corner < 2 else -1, :] = False
                mask[..., :, 0 if corner in (0, 3) else -1] = False
            index = mask.nonzero(as_tuple=True)
            pred_normals = _triangle_normals(pred_corners, corner, index, eps)
            gt_normals = _triangle_normals(gt_corners, corner, index, eps)
            cosine = (pred_normals * gt_normals).sum(dim=-1).clamp(-1, 1)
            error_sum = error_sum + (1 - cosine).sum()
            count += cosine.numel()
        if count >= 10:
            total = total + error_sum / count
    return total / 3
