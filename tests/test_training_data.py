"""Training crop, source mix, and coupled augmentation checks on CPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from xvggt.augmentation import SatelliteAugmentation, augment_ground_poses
from xvggt.crops import InfeasibleCrop, plan_centroid_crop
from xvggt.geometry import SquareSatelliteCrop, analytical_geo_transform, normalize_ground_geometry
from xvggt.model.projection import project_to_satellite


class TrainingDataTests(unittest.TestCase):
    def test_stitched_jpeg_crop_validates_metadata_and_preserves_native_pixels(self):
        try:
            from PIL import Image
            from xvggt.datasets import read_native_satellite_crop
        except ModuleNotFoundError as exc:
            if exc.name not in {"cv2", "PIL", "yaml"}:
                raise
            self.skipTest("Install the xvggt train extra to test native satellite images.")

        with TemporaryDirectory() as directory:
            path = Path(directory) / "stitched_z20.jpg"
            rgb = np.random.default_rng(4).integers(0, 256, (32, 48, 3), dtype=np.uint8)
            Image.fromarray(rgb).save(path)
            crop = SquareSatelliteCrop((5, 9), 8, 0.2, 28)
            with Image.open(path) as image:
                expected = np.asarray(image.crop((5, 9, 13, 17)).convert("RGB"))

            with patch.object(Image, "MAX_IMAGE_PIXELS", 100):
                result = read_native_satellite_crop(path, (48, 32), crop, stitched_jpeg=True)
                np.testing.assert_array_equal(result, expected)
                with self.assertRaisesRegex(ValueError, "dimensions disagree"):
                    read_native_satellite_crop(path, (47, 32), crop, stitched_jpeg=True)
                with self.assertRaises(Image.DecompressionBombError):
                    read_native_satellite_crop(path, (48, 32), crop, stitched_jpeg=False)

    def test_centroid_crop_keeps_margin_and_counts_physical_centres(self):
        cameras = np.array([[345.0, 287.0], [345.003, 287.003], [394.0, 316.0]])
        options = dict(source_wh=(1000, 1050), gsd=0.2, side_range_m=(150.0, 175.0), output_side=518)
        first = plan_centroid_crop(cameras, **options, rng=np.random.default_rng(11))
        reordered = plan_centroid_crop(cameras[::-1], **options, rng=np.random.default_rng(11))
        self.assertEqual(first, reordered)
        self.assertEqual(first.unique_camera_positions, 2)
        local_cameras = cameras - first.crop.origin_xy
        self.assertTrue((local_cameras >= 25).all())
        self.assertTrue((local_cameras <= first.crop.native_side_px - 25).all())
        fraction = (np.asarray(first.centroid_xy) - first.crop.origin_xy) / first.crop.native_side_px
        self.assertTrue(((fraction >= 1 / 6) & (fraction <= 5 / 6)).all())
        self.assertTrue(150.0 <= first.requested_side_m <= 175.0)
        with self.assertRaises(InfeasibleCrop):
            plan_centroid_crop(cameras - [1000, 0], **options, rng=np.random.default_rng(11))

    def test_analytical_projection_aligns_pixels_for_all_eight_augmentations(self):
        crop = SquareSatelliteCrop((0, 0), 41, 1.0, 41)
        camera0 = np.array([100.0, 200.0, 10.0], dtype=np.float32)
        camera_rotation = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float32)
        point = camera0 + np.array([4.0, 2.0, 1.0], dtype=np.float32)
        marker = np.zeros((41, 41), dtype=np.uint8)
        marker[15, 20] = 1  # Camera 0 lies at (16,17); the point is 4 m east and 2 m north.
        for delta in ((0.0, 0.0, 0.0), (3.0, 5.0, 1.0)):
            centres = np.stack((camera0, camera0 + np.array(delta, dtype=np.float32)))
            poses = np.concatenate((np.broadcast_to(camera_rotation, (2, 3, 3)), centres[..., None]), axis=-1)
            camera_map = centres[:, :2] - camera0[:2] + np.array([-4.0, 3.0], dtype=np.float32)
            for flip in (False, True):
                for k in range(4):
                    with self.subTest(co_located=delta == (0, 0, 0), flip=flip, rot90=k):
                        aug = SatelliteAugmentation(flip, k)
                        transformed = augment_ground_poses(poses, aug)
                        r, t = transformed[..., :3].transpose(0, 2, 1), transformed[..., 3:4]
                        world_to_camera = torch.from_numpy(np.concatenate((r, -(r @ t)), axis=-1))[None]
                        raster, world = aug.matrices()
                        pivot = centres.mean(axis=0)
                        world_point = pivot + world @ (point - pivot)
                        points = torch.from_numpy(np.broadcast_to(world_point, (1, 2, 1, 1, 3)).copy())
                        mask = torch.ones((1, 2, 1, 1), dtype=torch.bool)
                        local, local_points, radius = normalize_ground_geometry(world_to_camera, points, mask)
                        torch.testing.assert_close(local[0, 0], torch.eye(4)[:3], atol=1e-6, rtol=0)
                        target = analytical_geo_transform(
                            world_to_camera, torch.from_numpy(camera_map @ raster.T)[None], radius, crop.legacy_uv_span_m,
                            enu_to_crop=torch.from_numpy(raster @ world[:2, :2].T)[None],
                        )
                        pixels = crop.legacy_uv_to_output_pixels(project_to_satellite(local_points, target))
                        expected_xy = np.argwhere(aug.apply_raster(marker) == 1)[0, ::-1].copy()
                        expected = torch.from_numpy(expected_xy).float().expand_as(pixels)
                        torch.testing.assert_close(pixels, expected, atol=2e-5, rtol=0)

    def test_native_split_eligibility_and_balanced_source_requests(self):
        try:
            from xvggt.training_data import TrainingDataset
        except ModuleNotFoundError as exc:
            if exc.name not in {"cv2", "PIL", "yaml"}:
                raise
            self.skipTest("Install the xvggt train extra to test native training catalogues.")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            mega, kitti = root / "mega", root / "kitti"
            (mega / "splits").mkdir(parents=True)
            (mega / "splits/train.txt").write_text("kept\nexcluded\n")
            (mega / "splits/blacklist.txt").write_text("excluded\n")
            scores = mega / "pose_scores/kept"
            scores.mkdir(parents=True)
            (scores / "stems_ground.csv").write_text("a\nb\nc\nd\ne\n")
            ranked = np.tile(np.arange(5), (5, 1))
            distances = np.where(np.eye(5), 0.0, 60.0)
            distances[4, :] = distances[:, 4] = 90.0
            np.savez(scores / "pose_scores.npz", gg_ranking=ranked, gg_dists=distances)
            (kitti / "sequences/train").mkdir(parents=True)
            (kitti / "sequences/train/drive.json").write_text(json.dumps({"frame_data": [{}] * 8, "intervals": [[0, 6]]}))

            dataset = TrainingDataset(megadepth_root=mega, kitti_root=kitti, samples=64, seed=7)
            self.assertEqual(dataset.default_counts, (4,))
            self.assertEqual(dataset.eligible_scene_counts()["satkitti"][6], 1)
            self.assertEqual(dataset.eligible_scene_counts()["satkitti"][7], 0)
            for index in range(0, len(dataset), 2):
                self.assertEqual({dataset.dataset_at(index), dataset.dataset_at(index + 1)}, {"satmegadepth", "satkitti"})
            with self.assertRaisesRegex(ValueError, "native training split"):
                TrainingDataset(megadepth_root=mega, kitti_root=kitti, samples=1, megadepth_scenes=("excluded",))
