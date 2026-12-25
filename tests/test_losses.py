"""CPU checks for the original five training losses and their gradient paths."""

from dataclasses import replace
import math
import unittest

import torch

from test_model import IMAGE_SIZE, tiny_model
from xvggt.model._vggt.utils.pose_enc import extri_intri_to_pose_encoding
from xvggt.model.network import XVGGTOutput
from xvggt.model.projection import GeoTransform
from xvggt.training.losses import compute_training_losses


class TrainingLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from xvggt.training_data import TrainingBatch
        except ModuleNotFoundError as exc:
            if exc.name not in {"cv2", "PIL", "yaml"}:
                raise
            raise unittest.SkipTest("Install the xvggt train extra to test the training batch.") from exc
        cls.batch_type = TrainingBatch
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(19)
        images = (2, 4, IMAGE_SIZE, IMAGE_SIZE)
        row, col = torch.meshgrid(*(torch.linspace(-0.1, 0.1, IMAGE_SIZE),) * 2, indexing="ij")
        points = torch.stack((col, row, torch.ones_like(row)), dim=-1).expand(*images, 3).clone()
        dense_uv = 0.5 + points[..., :2]
        camera_uv = torch.tensor((0.53, 0.4)).expand(*images[:2], 2)
        intrinsics = torch.diag(torch.tensor((20.0, 20.0, 1.0))).expand(*images[:2], 3, 3)
        poses = torch.eye(4)[:3].expand(*images[:2], 3, 4)
        geo = GeoTransform.from_raw(torch.tensor([[0, 0, 1, 1, 0, 0, 0.5, 0.5]]).expand(2, -1))
        valid = torch.ones(images, dtype=torch.bool)
        self.batch = self.batch_type(
            ground=torch.rand(*images[:2], 3, *images[2:]), satellite=torch.rand(2, 3, *images[2:]),
            intrinsics=intrinsics, depth_m=points[..., 2], depth_valid=valid, content_valid=valid,
            camera_poses=poses, points_camera0=points, mean_radius_m=torch.ones(2), geo_parameters=geo.parameters,
            dense_target_uv=dense_uv, dense_target_valid=valid, annotated_camera_uv=camera_uv,
            camera_annotation_residual_m=torch.zeros(images[:2]), plans=(),
        )
        encoding = extri_intri_to_pose_encoding(poses, intrinsics, images[2:])
        self.perfect = XVGGTOutput(
            camera_pose_stages=(encoding,), world_to_camera=poses, intrinsics=intrinsics,
            camera_centers=torch.zeros(*images[:2], 3), world_points=points,
            point_confidence=torch.ones(images), geo_stages=(geo,), camera_uv=camera_uv, point_uv=dense_uv,
        )

    def test_v2_supervises_final_centroid_shape_and_scale(self):
        batch = replace(self.batch, satellite_gsd=torch.tensor([0.3, 0.4]))
        last = replace(self.perfect.geo_transform, log_scale=torch.full((2, 1), 0.2))
        shifts = torch.tensor([[0., 0.], [0., 0.], [0.3, 0.], [0.3, 0.]])
        output = replace(self.perfect, version="v2", camera_uv=self.perfect.camera_uv + shifts,
                         geo_stages=(self.perfect.geo_transform, last))
        losses = compute_training_losses(output, batch)
        factor = (IMAGE_SIZE - 1) / IMAGE_SIZE
        # Four of the six unordered pairs differ by 0.3.
        self.assertAlmostEqual(float(losses["loss_camera_centroid"]), 0.15 * factor, places=6)
        self.assertAlmostEqual(float(losses["loss_camera_relative"]), 0.2 * factor, places=6)
        self.assertAlmostEqual(float(losses["objective"]), 1 + 0.35 * factor, places=5)
        moved = compute_training_losses(replace(output, camera_uv=output.camera_uv + 0.25), batch)
        torch.testing.assert_close(losses["loss_camera_relative"], moved["loss_camera_relative"])
        with self.assertRaisesRegex(ValueError, "versions"):
            compute_training_losses(output, self.batch)

    def test_v2_uses_frame_validity_and_balances_scenes(self):
        valid = self.batch.depth_valid.clone()
        valid[0, :3] = False
        batch = replace(self.batch, satellite_gsd=torch.tensor([0.3, 0.4]), depth_valid=valid,
                        dense_target_valid=torch.zeros_like(valid))
        poses = self.perfect.camera_pose + torch.tensor([1., 0.])[:, None, None]
        points = self.perfect.world_points + torch.tensor([0.2, 0.0, 0.0])[None, None, None, None] * (
            torch.tensor([1., 0.])[:, None, None, None, None]
        )
        output = replace(self.perfect, version="v2", camera_pose_stages=(poses,), world_points=points)
        losses = compute_training_losses(output, batch)
        # One of five eligible frames has pose error. Each scene gets half the point weight.
        self.assertAlmostEqual(float(losses["loss_camera"]), 2.5 / 5)
        self.assertAlmostEqual(float(losses["loss_point_distance"]), 0.1, places=6)
        self.assertEqual(float(losses["loss_dense_uv"]), 0.0)

    def test_v2_normals_do_not_mix_views_and_gradients_reach_all_heads(self):
        from xvggt.training.losses import _normal_loss
        batch = replace(self.batch, satellite_gsd=torch.tensor([0.3, 0.4]))
        model = tiny_model("v2")
        with torch.autocast("cpu", dtype=torch.bfloat16):
            output = model(batch.ground, batch.satellite, batch.satellite_gsd)
        losses = compute_training_losses(output, batch)
        losses["objective"].backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
        points = torch.rand_like(batch.points_camera0)
        order = [2, 0, 3, 1]
        first = _normal_loss(points, batch.points_camera0, batch.depth_valid, interior=True)
        shuffled = _normal_loss(points[:, order], batch.points_camera0[:, order], batch.depth_valid[:, order], interior=True)
        torch.testing.assert_close(first, shuffled)

    def test_weights_and_reductions(self):
        pose = self.perfect.camera_pose
        pose_error = pose.new_tensor((2, 2, 2, 1, 1, 1, 1, 0.5, 0.5))
        geo = GeoTransform.from_raw(pose.new_tensor([[1, 0, 0, -1, 0, 0.5, 0.7, 0.1]]).expand(2, -1))
        predictions = replace(
            self.perfect,
            camera_pose_stages=(pose + 2 * pose_error, pose + pose_error),
            geo_stages=(geo, self.perfect.geo_transform),
            camera_uv=self.perfect.camera_uv + pose.new_tensor((0.1, -0.3)),
            point_uv=self.perfect.point_uv + pose.new_tensor((0.2, -0.4)),
            world_points=self.perfect.world_points + pose.new_tensor((0.25, 0, 0)),
            point_confidence=torch.full_like(self.perfect.point_confidence, 1.5),
        )
        losses = compute_training_losses(predictions, self.batch)
        camera = (2 * 0.6 + 1) / 2 * (2 + 1 + 0.5 * 0.5)
        point = 0.25 * 1.5 - 0.2 * math.log(1.5) + 0.25
        transform = 0.6 / 2 * (1 + 2 + 0.5 + 0.3)
        expected = {
            "loss_camera": camera, "loss_point": point, "loss_transform": transform,
            "loss_dense_uv": 0.3, "loss_camera_uv": 0.4,
            "objective": 5 * camera + point + transform + 0.3 + 0.4,
        }
        for name, value in expected.items():
            with self.subTest(name=name):
                torch.testing.assert_close(losses[name], torch.tensor(value), atol=1e-6, rtol=1e-6)

    def test_depth_content_and_in_crop_masks_at_sparse_thresholds(self):
        depth = torch.zeros_like(self.batch.depth_valid)
        content = depth.clone()
        dense = depth.clone()
        depth[0, 0].view(-1)[:102] = True
        content[0, 0].view(-1)[:101] = True
        content[1] = True
        depth[1, 1:] = True  # Camera reconstruction stays off when only later views have depth.
        dense[0, 0].view(-1)[:100] = True
        dense[0, 0].view(-1)[101] = True  # Excluded by the content mask.
        pose = self.perfect.camera_pose + torch.tensor((1.0, 4.0))[:, None, None]
        uv = self.perfect.point_uv + torch.where(dense[..., None], 0.25, 5.0)
        uv = uv.requires_grad_()
        predictions = replace(self.perfect, camera_pose_stages=(pose,), point_uv=uv)
        batch = replace(self.batch, depth_valid=depth, content_valid=content, dense_target_valid=dense)
        losses = compute_training_losses(predictions, batch)
        self.assertAlmostEqual(losses["loss_camera"].item(), 2.5)
        self.assertAlmostEqual(losses["loss_dense_uv"].item(), 0.25)
        gradient, = torch.autograd.grad(losses["loss_dense_uv"], uv)
        self.assertEqual(gradient.count_nonzero().item(), 200)
        self.assertTrue((gradient[~(dense & content & depth)] == 0).all())

        content[0, 0].view(-1)[0] = False
        depth[1] = False
        losses = compute_training_losses(predictions, batch)
        self.assertEqual(losses["loss_camera"].item(), 0)
        self.assertEqual(losses["loss_dense_uv"].item(), 0)
        gradient, = torch.autograd.grad(losses["loss_dense_uv"], uv)
        self.assertEqual(gradient.count_nonzero().item(), 0)

        depth[0, 0].view(-1)[1] = False
        losses = compute_training_losses(predictions, batch)
        self.assertEqual(losses["loss_point"].item(), 0)

    def test_surface_normal_and_point_outliers(self):
        target = self.perfect.world_points
        # z = 1 + x tilts this plane 45 degrees at all three scales.
        tilted = target + target[..., :1] * target.new_tensor((0, 0, 1))
        losses = compute_training_losses(replace(self.perfect, world_points=tilted), self.batch)
        self.assertAlmostEqual(losses["loss_point_normals"].item(), 1 - math.sqrt(0.5), places=6)

        # Vary the error across pixels so the strict threshold excludes the upper tail.
        shift = torch.linspace(0, 2, target[..., 0].numel())
        shifted = target + shift.reshape(*target.shape[:-1], 1) * target.new_tensor((0, 0, 1))
        losses = compute_training_losses(replace(self.perfect, world_points=shifted), self.batch)
        expected = shift[shift < shift.quantile(0.98, interpolation="nearest")].mean()
        torch.testing.assert_close(losses["loss_point_distance"], expected)
        torch.testing.assert_close(losses["loss_point_confidence"], expected)

    def test_model_backward_with_all_five_losses(self):
        model = tiny_model()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            predictions = model(self.batch.ground, self.batch.satellite)
            losses = compute_training_losses(predictions, self.batch)
        self.assertEqual(losses["objective"].dtype, torch.float32)
        camera = model.camera_head.pose_branch.fc2.weight
        point = model.point_head.scratch.output_conv2[-1].weight
        geo = model.geo_head.pose_branch.fc2.weight
        for term, parameters in (
            ("loss_camera", (camera,)), ("loss_point", (point,)), ("loss_transform", (geo,)),
            ("loss_dense_uv", (point, geo)), ("loss_camera_uv", (camera, geo)),
        ):
            with self.subTest(term=term):
                for gradient in torch.autograd.grad(losses[term], parameters, retain_graph=True):
                    self.assertTrue(gradient.isfinite().all())
                    self.assertGreater(gradient.abs().max().item(), 0)
        losses["objective"].backward()
        for parameter in (camera, point, geo, model.aggregator.sat_camera_token, model.aggregator.sat_register_token):
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.abs().max().item(), 0)

    def test_nonfinite_supervised_predictions_fail(self):
        stage = replace(self.perfect.geo_transform, log_scale=torch.full((2, 1), float("inf")))
        with self.assertRaisesRegex(FloatingPointError, "Non-finite X-VGGT loss"):
            compute_training_losses(replace(self.perfect, geo_stages=(stage,)), self.batch)
