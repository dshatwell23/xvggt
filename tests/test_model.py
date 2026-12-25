"""Small CPU forwards and checkpoint contracts for the Stage 1 port."""

import os
from functools import partial
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from xvggt import XVGGT
from xvggt.model import network
from xvggt.model._vggt.layers.patch_embed import PatchEmbed
from xvggt.model.aggregator import JointAggregator, _expand_roles
from xvggt.model.checkpoints import initialize_from_vggt, load_trained_weights
from xvggt.model.projection import GeoTransform, project_to_satellite


IMAGE_SIZE = 28
EMBED_DIM = 32
POINT_HEAD = {
    "features": 16,
    "out_channels": [16, 16, 16, 16],
    "intermediate_layer_idx": [0, 1, 2, 3],
}


def tiny_aggregator(image_size):
    return JointAggregator(
        image_size,
        patch_embed=PatchEmbed(img_size=image_size, patch_size=14, in_chans=3, embed_dim=EMBED_DIM),
        embed_dim=EMBED_DIM,
        depth=4,
        num_heads=4,
    )


def tiny_model(version="v1"):
    with (
        patch.object(network, "JointAggregator", tiny_aggregator),
        patch.object(network, "DPTHead", partial(network.DPTHead, **POINT_HEAD)),
    ):
        model = XVGGT(image_size=IMAGE_SIZE, version=version)
    # Untrained relu FOV outputs can be zero. Keep the fixture's cameras defined.
    with torch.no_grad():
        model.camera_head.pose_branch.fc2.bias[-2:].fill_(0.5)
    return model


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.manual_seed(19)

    def test_production_model_shapes_without_allocating_weights(self):
        with torch.device("meta"):
            model = XVGGT()
        state = model.state_dict()
        self.assertEqual(model.image_size, 518)
        self.assertEqual(len(model.aggregator.frame_blocks), 24)
        self.assertEqual(len(model.aggregator.global_blocks), 24)
        self.assertEqual(state["aggregator.patch_embed.pos_embed"].shape, (1, 1370, 1024))
        self.assertEqual(state["aggregator.sat_register_token"].shape, (1, 1, 4, 1024))
        self.assertEqual(state["geo_head.pose_branch.fc2.weight"].shape, (8, 1024))

    def test_cpu_forward_and_backpropagation(self):
        model = tiny_model()
        ground = torch.rand(2, 3, 3, IMAGE_SIZE, IMAGE_SIZE)
        satellite = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE)
        out = model(ground, satellite)

        self.assertEqual(len(out.camera_pose_stages), 4)
        self.assertEqual(len(out.geo_stages), 4)
        self.assertEqual(out.camera_pose.shape, (2, 3, 9))
        self.assertEqual(out.geo_transform.parameters.shape, (2, 8))
        self.assertEqual(out.world_to_camera.shape, (2, 3, 3, 4))
        self.assertEqual(out.intrinsics.shape, (2, 3, 3, 3))
        self.assertEqual(out.camera_uv.shape, (2, 3, 2))
        self.assertEqual(out.world_points.shape, (2, 3, IMAGE_SIZE, IMAGE_SIZE, 3))
        self.assertEqual(out.point_confidence.shape, (2, 3, IMAGE_SIZE, IMAGE_SIZE))
        self.assertEqual(out.point_uv.shape, (2, 3, IMAGE_SIZE, IMAGE_SIZE, 2))
        self.assertTrue(torch.isfinite(out.camera_uv).all())
        self.assertTrue(torch.isfinite(out.point_uv).all())
        self.assertTrue(torch.isfinite(out.intrinsics).all())

        (out.camera_uv.square().mean() + out.point_uv.square().mean()).backward()
        for parameter in (
            model.aggregator.sat_camera_token,
            model.camera_head.pose_branch.fc2.weight,
            model.point_head.scratch.output_conv2[-1].weight,
            model.geo_head.pose_branch.fc2.weight,
        ):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().max().item(), 0)

    def test_checkpointed_point_chunks_preserve_predictions_and_gradients(self):
        head = tiny_model().point_head
        scenes, views, start = 4, 7, 5
        images = torch.rand(scenes, views, 3, IMAGE_SIZE, IMAGE_SIZE)
        layers = tuple(torch.randn(scenes, views, start + 4, 2 * EMBED_DIM, requires_grad=True) for _ in range(4))
        gradient_inputs = (*layers, *head.parameters())

        def run(**kwargs):
            points, confidence = head(list(layers), images, start, **kwargs)
            total = points.square().mean() + confidence.mean()
            return (points, confidence), torch.autograd.grad(total, gradient_inputs)

        expected, expected_gradients = run()
        images_per_allocation = []
        hook = head.scratch.output_conv2.register_forward_pre_hook(
            lambda _, inputs: images_per_allocation.append(inputs[0].shape[0])
        )
        try:
            actual, actual_gradients = run(frames_chunk_size=2, checkpoint_chunks=True)
        finally:
            hook.remove()

        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_gradients, expected_gradients, atol=1e-6, rtol=1e-5)
        self.assertEqual(max(images_per_allocation), 8)
        self.assertGreater(len(images_per_allocation), 4)  # Recomputed chunks during backward.

    def test_role_order_for_two_scenes(self):
        ground_roles = torch.tensor([[[[10.0]], [[20.0]]]])
        satellite = torch.tensor([[[[30.0]]]])
        for views, expected in ((2, [10, 30]), (4, [10, 20, 20, 30])):
            self.assertEqual(_expand_roles(ground_roles, satellite, 2, views).flatten().tolist(), expected * 2)

    def test_projection_orientation_and_collinear_reference(self):
        transform = GeoTransform(
            gravity=torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
            yaw=torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
            log_scale=torch.tensor([[2.0], [2.0]]).log(),
            translation=torch.tensor([[0.25, 0.5], [0.5, 0.25]]),
        )
        point = torch.tensor([[[1.0, 2.0, 3.0]], [[3.0, 1.0, 2.0]]])
        expected = torch.tensor([[[4.25, -1.5]], [[2.5, 4.25]]])
        torch.testing.assert_close(project_to_satellite(point, transform), expected, atol=1e-5, rtol=0)

    def test_trained_checkpoint_strict_loading(self):
        state = tiny_model().state_dict()
        restored = tiny_model()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pt"
            torch.save({"model": {f"module.{key}": value for key, value in state.items()}, "prev_epoch": 3}, path)
            load_trained_weights(restored, path)
            for key, value in restored.state_dict().items():
                torch.testing.assert_close(value, state[key], rtol=0, atol=0)

            # Reject shape errors before overwriting even a compatible tensor.
            state["aggregator.camera_token"] = torch.zeros_like(state["aggregator.camera_token"])
            state["geo_head.embed_pose.weight"] = torch.zeros(1, 8)
            before = restored.aggregator.camera_token.detach().clone()
            torch.save(state, path)
            with self.assertRaisesRegex(RuntimeError, r"Shape mismatches.*geo_head\.embed_pose\.weight"):
                load_trained_weights(restored, path)
            torch.testing.assert_close(restored.aggregator.camera_token, before)

    def test_vanilla_checkpoint_keeps_new_readout_and_tokens(self):
        source = tiny_model().state_dict()
        model = tiny_model()
        readout = model.geo_head.pose_branch.fc2.weight.detach().clone()
        satellite_token = model.aggregator.sat_camera_token.detach().clone()
        state = {
            key: tensor for key, tensor in source.items()
            if not key.startswith(("geo_head.", "aggregator.sat_"))
        }
        state["depth_head.example"] = torch.ones(1)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "vanilla.pt"
            torch.save(state, path)
            initialize_from_vggt(model, path)
        torch.testing.assert_close(model.aggregator.frame_blocks[0].attn.qkv.weight, source["aggregator.frame_blocks.0.attn.qkv.weight"])
        torch.testing.assert_close(model.geo_head.embed_pose.weight, source["camera_head.embed_pose.weight"][:, :8])
        torch.testing.assert_close(model.geo_head.pose_branch.fc1.weight, source["camera_head.pose_branch.fc1.weight"])
        torch.testing.assert_close(model.geo_head.pose_branch.fc2.weight, readout)
        torch.testing.assert_close(model.aggregator.sat_camera_token, satellite_token)

    def test_versioned_inputs_and_refinement_gradients(self):
        from xvggt.model.geo_head import camera_up_prior

        ground = torch.rand(2, 4, 3, IMAGE_SIZE, IMAGE_SIZE)
        satellite = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE)
        gsd = torch.tensor([0.25, 0.5])
        v1 = tiny_model().eval()
        with torch.no_grad():
            torch.testing.assert_close(v1(ground, satellite).camera_uv, v1(ground, satellite, gsd).camera_uv)
        model = tiny_model("v2")
        for invalid in (None, gsd[:1], -gsd, gsd * float("nan")):
            with self.assertRaisesRegex(ValueError, "satellite_gsd"):
                model(ground, satellite, invalid)
        deltas = []
        def capture(_module, _inputs, result):
            result.retain_grad()
            deltas.append(result)
        hook = model.geo_head.pose_branch.register_forward_hook(capture)
        output = model(ground, satellite, gsd)
        hook.remove()
        prior = camera_up_prior(output.world_to_camera)
        self.assertFalse(prior.requires_grad)
        for stage in output.geo_stages:
            torch.testing.assert_close(stage.gravity, prior)
        output.geo_transform.translation.sum().backward()
        self.assertEqual(len(deltas), 4)
        for delta in deltas:
            torch.testing.assert_close(delta.grad[..., 6:], torch.ones_like(delta[..., 6:]))
        self.assertGreater(model.geo_head.gsd_embedding[-1].weight.grad.abs().sum(), 0)

    def test_plain_state_version_detection_and_mismatch(self):
        from xvggt.model.checkpoints import load_model

        with TemporaryDirectory() as folder, patch("xvggt.model.checkpoints.XVGGT", tiny_model):
            path = Path(folder) / "model.pt"
            for version in ("v1", "v2"):
                state = tiny_model(version).state_dict()
                torch.save(state, path)
                self.assertEqual(load_model(path).version, version)
            torch.save({"model": state, "model_version": "v1"}, path)
            with self.assertRaisesRegex(ValueError, "model_version"):
                load_model(path)

    @unittest.skipUnless(os.environ.get("XVGGT_LEGACY_ROOT"), "requires the CrossView3D/vggt reference checkout")
    def test_legacy_cpu_forward_with_same_small_weights(self):
        legacy_root = Path(os.environ["XVGGT_LEGACY_ROOT"]).resolve()
        sys.path.insert(0, str(legacy_root))
        try:
            from vggt.models import xvggt_v2 as legacy
            from vggt.models import aggregator_xview as legacy_aggregator
        finally:
            sys.path.remove(str(legacy_root))

        # A meta-device check compares all production keys and shapes against the oracle.
        with (
            torch.device("meta"),
            patch.object(legacy_aggregator, "vit_large", partial(legacy_aggregator.vit_large, drop_path_uniform=True)),
        ):
            original = legacy.VGGT(enable_depth=False, enable_track=False, enable_geo=True)
            self.assertEqual(
                {key: value.shape for key, value in original.state_dict().items()},
                {key: value.shape for key, value in XVGGT().state_dict().items()},
            )

        with (
            patch.object(legacy, "Aggregator", partial(legacy.Aggregator, depth=4, num_heads=4, patch_embed="conv")),
            patch.object(legacy, "DPTHead", partial(legacy.DPTHead, **POINT_HEAD)),
        ):
            original = legacy.VGGT(
                img_size=IMAGE_SIZE, embed_dim=EMBED_DIM,
                enable_depth=False, enable_track=False, enable_geo=True,
            ).eval()
        model = tiny_model().eval()
        original.load_state_dict(model.state_dict(), strict=True)
        ground = torch.rand(2, 3, 3, IMAGE_SIZE, IMAGE_SIZE)
        satellite = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE)
        with torch.inference_mode():
            old = original(ground, satellite)
            new = model(ground, satellite)
        for actual, expected in zip(new.camera_pose_stages, old["pose_enc_list"], strict=True):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for actual, expected in zip(new.geo_stages, old["theta_list"], strict=True):
            torch.testing.assert_close(actual.parameters, expected["theta"], atol=0, rtol=0)
        extrinsics, intrinsics = legacy.pose_encoding_to_extri_intri(old["pose_enc"], (IMAGE_SIZE, IMAGE_SIZE))
        torch.testing.assert_close(new.world_to_camera, extrinsics, atol=0, rtol=0)
        torch.testing.assert_close(new.intrinsics, intrinsics, atol=0, rtol=0)
        for actual, key in (
            (new.world_points, "world_points"),
            (new.point_confidence, "world_points_conf"),
            (new.camera_uv, "sat_cam_uv"),
            (new.point_uv, "sat_uv"),
        ):
            torch.testing.assert_close(actual, old[key], atol=0, rtol=0)
