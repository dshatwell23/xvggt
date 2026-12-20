"""CPU check of the analytical transform against native tile pixel locations."""

import unittest

import torch

from xvggt.geometry import SquareSatelliteCrop, analytical_geo_transform
from xvggt.model.projection import project_to_satellite


class GeometryTests(unittest.TestCase):
    def test_analytical_projection_lands_at_expected_resized_pixel(self):
        crop = SquareSatelliteCrop(
            origin_xy=(40, 20), native_side_px=8, native_gsd_m_per_px=2.0, output_side_px=20,
        )
        # Camera 0 looks east, with camera right pointing south and camera down
        # pointing down. Camera 1 is 4 m east and 2 m north of camera 0.
        rotation = torch.tensor([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        centres = torch.tensor([[100.0, 200.0, 4.0], [104.0, 202.0, 4.0]])
        translations = -(centres @ rotation.T)[..., None]
        poses = torch.cat((rotation.expand(2, -1, -1), translations), dim=-1)[None]
        camera_pixels = torch.tensor([[[42.0, 24.0], [44.0, 23.0]]])

        # A point 2 m east, 4 m north, and 4 m above camera 0 is at source
        # pixel (43, 22), or crop pixel (3, 2). After an 8-to-20 resize its
        # centre is (8.25, 5.75). The local point uses the 6 m VGGT radius.
        local_points = torch.tensor([[[0.0, 0.0, 0.0], [-4.0 / 6, -4.0 / 6, 2.0 / 6], [0.0, 0.0, -1.0]]])
        # The first point is camera 0. The third is 6 m west, outside the crop.
        expected_pixels = torch.tensor([[[5.75, 10.75], [8.25, 5.75], [-1.75, 10.75]]])

        self.assertAlmostEqual(crop.output_gsd_m_per_px, 0.8)
        self.assertAlmostEqual(crop.legacy_uv_span_m, 15.2)
        for name, view_poses, view_pixels in (
            ("moving", poses, camera_pixels),
            ("co-located", poses[:, :1].expand_as(poses), camera_pixels[:, :1].expand_as(camera_pixels)),
        ):
            with self.subTest(cameras=name):
                transform = analytical_geo_transform(
                    view_poses, crop.source_pixels_to_metric(view_pixels), torch.tensor([6.0]), crop.legacy_uv_span_m,
                )
                output_pixels = crop.legacy_uv_to_output_pixels(project_to_satellite(local_points, transform))
                torch.testing.assert_close(transform.yaw, torch.tensor([[0.0, 1.0]]), atol=1e-6, rtol=0)
                torch.testing.assert_close(output_pixels, expected_pixels, atol=2e-5, rtol=0)
