"""Original X-VGGT objective using analytical georeferencing labels."""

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

    Run the model on ``batch.ground`` and ``batch.satellite`` before calling this.
    The loss reductions and pose targets use FP32 even during mixed-precision training.
    """
    with torch.autocast(batch.ground.device.type, enabled=False):
        valid = batch.depth_valid & batch.content_valid
        translation, rotation, fov = _camera_terms(predictions, batch, valid)
        camera = translation + rotation + 0.5 * fov
        confidence, distance, normals = _point_terms(predictions, batch.points_camera0, valid)
        point = confidence + distance + normals

        gravity, yaw, log_scale, offset = _transform_terms(predictions, batch.geo_parameters)
        transform = (gravity + yaw + log_scale + offset).clamp(max=100)
        mask = valid & batch.dense_target_valid
        predicted_uv = predictions.point_uv[mask].float()
        if len(predicted_uv) >= 100:
            dense = _bounded((predicted_uv - batch.dense_target_uv[mask].float()).abs().mean())
        else:
            dense = predicted_uv[:0].sum()  # Keep the projection graph connected when supervision is sparse.
        camera_uv = _bounded((predictions.camera_uv.float() - batch.annotated_camera_uv.float()).abs().sum(dim=-1).mean())
        objective = 5 * camera + point + (transform + dense + camera_uv).clamp(max=100)

    if not torch.isfinite(torch.stack((camera, point, gravity, yaw, log_scale, offset, dense, camera_uv))).all():
        raise FloatingPointError("Non-finite X-VGGT loss. Check the predictions and training targets.")
    return {
        "objective": objective,
        "loss_camera": camera,
        "loss_camera_translation": translation,
        "loss_camera_rotation": rotation,
        "loss_camera_fov": fov,
        "loss_point": point,
        "loss_point_confidence": confidence,
        "loss_point_distance": distance,
        "loss_point_normals": normals,
        "loss_transform": transform,
        "loss_transform_gravity": gravity,
        "loss_transform_yaw": yaw,
        "loss_transform_log_scale": log_scale,
        "loss_transform_translation": offset,
        "loss_dense_uv": dense,
        "loss_camera_uv": camera_uv,
    }


def _stage_average(stages: list[Tensor]) -> Tensor:
    return sum(0.6 ** (len(stages) - index - 1) * stage for index, stage in enumerate(stages)) / len(stages)


def _bounded(loss: Tensor) -> Tensor:
    # Preserve the legacy cap on finite errors and let the objective report non-finite values.
    return torch.where(loss.isfinite(), loss.clamp(-100, 100), loss)


def _camera_terms(predictions: XVGGTOutput, batch: "TrainingBatch", valid: Tensor) -> Tensor:
    # The first ground view gates all poses in its scene.
    eligible = valid[:, 0].sum(dim=(-1, -2)) > 100
    target = extri_intri_to_pose_encoding(
        batch.camera_poses[eligible].float(), batch.intrinsics[eligible].float(), batch.ground.shape[-2:],
    )
    stages = []
    for prediction in predictions.camera_pose_stages:
        error = _bounded((prediction[eligible].float() - target).abs())
        # Divide by at least one pose so an empty selection returns a connected zero.
        means = error.sum(dim=(0, 1)) / max(error.shape[0] * error.shape[1], 1)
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


def _triangle_normals(corners: tuple[Tensor, ...], corner: int, index: tuple[Tensor, ...]) -> Tensor:
    centre = corners[corner][index]
    previous = corners[corner - 1][index] - centre
    following = corners[(corner + 1) % 4][index] - centre
    return F.normalize(torch.cross(previous, following, dim=-1), dim=-1, eps=1e-8)


def _normal_loss(points: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    total = points.new_zeros(())
    for step in (1, 2, 4):
        pred_corners = _quad_corners(points[:, :, ::step, ::step])
        gt_corners = _quad_corners(target[:, :, ::step, ::step])
        masks = _quad_corners(valid[:, :, ::step, ::step])
        error_sum, count = points.new_zeros(()), 0
        for corner in range(4):
            mask = masks[corner] & masks[corner - 1] & masks[(corner + 1) % 4]
            index = mask.nonzero(as_tuple=True)
            pred_normals = _triangle_normals(pred_corners, corner, index)
            gt_normals = _triangle_normals(gt_corners, corner, index)
            cosine = (pred_normals * gt_normals).sum(dim=-1).clamp(-1, 1)
            error_sum = error_sum + (1 - cosine).sum()
            count += cosine.numel()
        if count >= 10:
            total = total + error_sum / count
    return total / 3
