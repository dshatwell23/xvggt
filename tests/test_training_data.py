"""Training crop, source mix, and coupled augmentation checks on CPU."""

from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from xvggt.augmentation import SatelliteAugmentation, augment_ground_poses
from xvggt.crops import InfeasibleCrop, plan_centroid_crop
from xvggt.geometry import SquareSatelliteCrop, analytical_geo_transform, normalize_ground_geometry
from xvggt.model.projection import project_to_satellite


class TrainingDataTests(unittest.TestCase):
    def test_empty_ground_depth_retries_within_the_crop_budget(self):
        try:
            from xvggt import training_data as data
            from xvggt.datasets import Frame, GroundView, ViewSelection
        except ModuleNotFoundError as exc:
            if exc.name not in {"cv2", "PIL", "yaml"}:
                raise
            self.skipTest("Install the xvggt train extra to test ground depth retries.")

        pose = np.eye(4, dtype=np.float32)[:3]
        k = np.eye(3, dtype=np.float32)
        frames = tuple(Frame(str(i), Path(str(i)), Path("depth"), k, pose, np.zeros(2)) for i in range(4))
        selection = ViewSelection(frames, Path("tile"), (512, 512), np.full((4, 2), 256.), 1.)
        scene = Mock(scene_id="0070", view_capacity=4)
        scene.select.return_value = selection
        rgb = np.zeros((14, 28, 3), dtype=np.uint8)
        points = np.ones_like(rgb, dtype=np.float32)
        mask = np.ones((14, 28), dtype=bool)
        valid = GroundView(rgb, mask.astype(np.float32), k, pose, points, mask, mask)
        empty = GroundView(rgb, np.zeros_like(valid.depth_m), k, pose, points, ~mask, mask)
        request = data.TrainingRequest(70651, 4, 0.5)
        with (
            patch.object(data, "load_megadepth_scenes", return_value=(scene,)),
            patch.object(data, "load_kitti_scenes", return_value=(scene,)),
            patch.object(data, "read_native_satellite_crop", return_value=rgb),
            patch.object(data, "augment_satellite_colors", side_effect=lambda image, *_: image),
            patch.object(data, "augment_ground_colors", side_effect=lambda image, *_: image),
            patch.object(data, "load_ground_view") as read,
            redirect_stderr(StringIO()) as errors,
        ):
            dataset = data.TrainingDataset(megadepth_root=Path(), kitti_root=Path(), samples=80000, seed=42, image_size=28)
            initial = dataset.plan(request)
            read.side_effect = ([empty] * 7 + [valid]) * 2
            first, second = dataset[request], dataset[request]
            plan, = first.plans
            self.assertEqual(plan.crop_retries, 1)
            self.assertEqual(plan.augmentation_seed, second.plans[0].augmentation_seed)
            self.assertNotEqual(plan.augmentation_seed, initial.augmentation_seed)
            self.assertEqual((plan.scene_id, plan.request, plan.target_hw), ("0070", request, (14, 28)))
            self.assertEqual(first.depth_valid.sum().item(), mask.size)
            self.assertIn("request 70651", errors.getvalue())

            scene.select.reset_mock()
            scene.select.side_effect = [InfeasibleCrop("outside tile")] + [selection] * 15
            read.side_effect = None
            read.return_value = empty
            with self.assertRaisesRegex(RuntimeError, "70651.*Exhausted 16"):
                dataset[request]
            self.assertEqual(scene.select.call_count, 16)

            scene.select.side_effect = None
            read.side_effect = OSError("bad depth file")
            with self.assertRaisesRegex(RuntimeError, "70651.*bad depth file"):
                dataset[request]
            self.assertEqual(scene.select.call_count, 17)

    def test_v2_masks_follow_each_rgb_layout_and_only_gate_dense_map_loss(self):
        try:
            from PIL import Image
            from xvggt import training_data as data
            from xvggt.datasets import Frame, ViewSelection
        except ModuleNotFoundError as exc:
            if exc.name not in {"cv2", "PIL", "yaml"}:
                raise
            self.skipTest("Install the xvggt train extra to test sky masks.")

        with (
            TemporaryDirectory() as folder,
            patch.object(data, "augment_satellite_colors", side_effect=lambda image, *_: image),
            patch.object(data, "augment_ground_colors", side_effect=lambda image, *_: image),
        ):
            root = Path(folder)
            Image.new("RGB", (64, 64)).save(root / "map.jpg")
            Image.fromarray(np.full((56, 56), 256, dtype=np.uint16)).save(root / "depth.png")
            k = np.array([[50, 0, 28], [0, 50, 28], [0, 0, 1]], dtype=np.float32)
            sky = np.zeros((56, 56), dtype=np.uint8)
            sky[:, :28] = 255
            samples = []
            for name, image, relative in (
                ("satmegadepth", "processed/0058/a.jpg", "0058/a.png"),
                ("satkitti", "raw/data/drive/b.png", "raw/data/drive/b.png"),
            ):
                rgb = root / image
                rgb.parent.mkdir(parents=True)
                Image.new("RGB", (56, 56)).save(rgb)
                frame = Frame("test", rgb, root / "depth.png", k, np.eye(4, dtype=np.float32)[:3], np.zeros(2))
                selected = ViewSelection((frame,), root / "map.jpg", (64, 64), np.array([[32., 32.]]), 0.5)
                crop = data.CropPlan(SquareSatelliteCrop((4, 4), 56, 0.5, 28), 28., (32., 32.), 1)
                plan = data.TrainingPlan(data.TrainingRequest(0), name, "scene", selected, crop,
                                         (14, 28), SatelliteAugmentation(horizontal_flip=True), 42, 0)
                original = data.load_training_plan(plan)
                mask_path = root / "sky_masks/skyseg_xvggt_v1" / relative
                mask_path.parent.mkdir(parents=True)
                Image.fromarray(sky).save(mask_path)
                sample = data.load_training_plan(replace(plan, mask_dataset_root=root))
                samples.append(sample)
                self.assertTrue(torch.equal(original.depth_valid, sample.depth_valid))
                self.assertTrue(torch.equal(original.points_camera0, sample.points_camera0))
                # The left half was sky before the horizontal flip. Padding is excluded.
                self.assertTrue(sample.dense_target_valid[0, 0, 7:21, :10].all())
                self.assertFalse(sample.dense_target_valid[..., -10:].any())
                self.assertFalse(sample.dense_target_valid[..., :7, :].any())
            batch = data.collate_training_batches(samples).to("cpu")
            torch.testing.assert_close(batch.satellite_gsd, torch.ones(2))
            with self.assertRaisesRegex(ValueError, "Cannot mix"):
                data.collate_training_batches([original, samples[0]])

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
