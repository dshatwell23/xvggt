"""Hand-computed coverage, coordinate and signed-pose cases for public scoring."""

from collections import Counter
from contextlib import redirect_stdout
from functools import partial
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

try:
    from PIL import Image
    from xvggt.datasets import EvaluationSample
    from xvggt.evaluate import COUNT_FIELDS, evaluate_episodes
    from xvggt.figures import check_validation_figures, write_validation_figures
    from xvggt.manifest import VALIDATION_SPLITS, load_benchmark, load_validation_manifest
    from xvggt.metrics import dense_map_metrics, relative_pose_metrics
    from xvggt.validation import _summarize_validation, select_figure_sequences, validate
except ModuleNotFoundError as exc:
    if exc.name not in {"cv2", "PIL", "yaml"}:
        raise
    raise unittest.SkipTest("Install the xvggt eval extra to test the evaluator.") from exc


class EvaluationTests(unittest.TestCase):
    def test_frozen_benchmark_identity_and_coverage(self):
        for dataset, first in (("satkitti", "legacy_xvggt_test_00010"), ("metropolis", "legacy_xvggt_test_full_00009")):
            with self.subTest(dataset=dataset):
                episodes = load_benchmark(dataset)
                self.assertEqual(len(episodes), 1024)
                self.assertEqual(episodes[0].sequence_id, first)
                self.assertTrue(all(len(episode.view_ids) == len(set(episode.view_ids)) == 16 for episode in episodes))

    def test_v2_evaluation_supplies_resized_gsd_and_scores_without_sky_masks(self):
        from test_model import IMAGE_SIZE, tiny_model

        model = tiny_model("v2")
        episode = load_validation_manifest(image_size=IMAGE_SIZE)[0]
        views = len(episode.view_ids)
        poses = torch.eye(4)[:3].repeat(1, views, 1, 1)
        poses[0, :, 0, 3] = -torch.arange(views)
        sample = EvaluationSample(
            ground=torch.rand(1, views, 3, IMAGE_SIZE, IMAGE_SIZE),
            satellite=torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE),
            world_to_camera_m=poses, world_points_m=torch.ones(1, views, IMAGE_SIZE, IMAGE_SIZE, 3),
            depth_valid=torch.ones(1, views, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.bool),
            annotated_camera_xy_m=-poses[..., :2, 3], satellite_path="fixture.png",
        )
        with (patch("xvggt.evaluate.load_episode", return_value=sample),
              patch.object(model, "forward", wraps=model.forward) as forward, redirect_stdout(StringIO())):
            rows = evaluate_episodes(model, [episode], {episode.dataset: Path(".")}, device="cpu")
        supplied = forward.call_args.kwargs["satellite_gsd"]
        torch.testing.assert_close(supplied, torch.tensor([episode.crop.output_gsd_m_per_px]))
        self.assertTrue(np.isfinite(rows[0]["camera_localization_m_mean"]))
        self.assertTrue(model.training)

    def test_dense_keeps_full_off_crop_prediction_error(self):
        target = torch.tensor([[0.0, 0.25], [1.0, 1.0], [-0.01, 0.5]])
        predicted = torch.tensor([[-0.5, 0.25], [1.0, 1.0], [10.0, 10.0]])
        result = dense_map_metrics(predicted, target, span_m=12)
        self.assertEqual(result["dense_georegistration_m_mean"], 3.0)
        self.assertEqual(result["dense_valid_depth_count"], 3)
        self.assertEqual(result["dense_eligible_pixel_count"], 2)
        self.assertEqual(result["dense_prediction_outside_count"], 1)
        result = dense_map_metrics(predicted[2:], target[2:], span_m=12)
        self.assertIsNone(result["dense_georegistration_m_mean"])
        self.assertEqual(result["dense_eligible_pixel_count"], 0)

    def test_signed_translation_and_inclusive_one_centimetre_threshold(self):
        target = np.repeat(np.eye(4)[None, :3], 3, axis=0)
        target[1:, 0, 3] = (-0.009, -0.010)
        predicted = target.copy()
        predicted[..., 3] *= -1
        camera_xy = -target[:, :2, 3]
        result = relative_pose_metrics(predicted, target, camera_xy)
        self.assertEqual(result["relative_rotation_pair_count"], 3)
        self.assertEqual(result["relative_translation_pair_count"], 1)
        self.assertEqual(result["relative_translation_excluded_pair_count"], 2)
        self.assertAlmostEqual(result["relative_translation_deg_mean"], 180.0)
        self.assertEqual(result["joint_auc@30"], 0.0)

    def test_stationary_sequence_has_rotation_only_auc(self):
        poses = np.repeat(np.eye(4)[None, :3], 2, axis=0)
        poses[1, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        result = relative_pose_metrics(poses, poses, np.zeros((2, 2)))
        self.assertEqual(result["relative_rotation_pair_count"], 1)
        self.assertEqual(result["relative_translation_pair_count"], 0)
        self.assertEqual(result["reconstruction_rotation_only_count"], 1)
        self.assertIsNone(result["rta_auc@30"])
        self.assertAlmostEqual(result["rra_auc@30"], 27.5 / 30.0)
        self.assertEqual(result["joint_auc@30"], result["rra_auc@30"])


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = load_validation_manifest()

    @staticmethod
    def _row(dataset, localization_m):
        return {**dict.fromkeys(COUNT_FIELDS, 0), "dataset": dataset, "camera_count": 16,
                "camera_localization_m_mean": localization_m, "dense_georegistration_m_mean": 2 * localization_m}

    def test_frozen_validation_manifest_preserves_splits_and_crop_sizes(self):
        counts = Counter((episode.dataset, episode.split) for episode in self.episodes)
        self.assertEqual(counts, {(name, split): 256 for name, split in VALIDATION_SPLITS.items()})
        for episode in self.episodes:
            self.assertEqual(len(set(episode.view_ids)), 16)
            metres = episode.crop.native_side_px * episode.crop.native_gsd_m_per_px
            if episode.dataset == "satmegadepth":
                self.assertIsNone(episode.satellite_source_index)
                self.assertTrue(200 <= metres <= 250)
            else:
                self.assertIsNotNone(episode.satellite_source_index)
                self.assertAlmostEqual(metres, 150.0)

    def test_validation_smoke_respects_manifest_order_and_does_not_rank_checkpoint(self):
        roots = {dataset: Path(dataset) for dataset in VALIDATION_SPLITS}
        model = torch.nn.Identity()
        model.image_size = 518
        first = [next(ep for ep in self.episodes if ep.dataset == dataset) for dataset in roots]
        expected = tuple(ep for ep in self.episodes if ep in first)
        rows = [self._row(ep.dataset, 5.0) for ep in expected]
        with patch("xvggt.validation.evaluate_episodes", return_value=rows) as scorer:
            _, report = validate(model, roots, device="cpu", limit_per_dataset=1)
        scorer.assert_called_once_with(model, expected, roots, device="cpu", on_episode=None)
        self.assertEqual(report["sequences_evaluated"], 3)
        self.assertFalse(report["complete_validation"])
        self.assertIsNone(report["selection_score_m"])

    def test_full_validation_score_averages_the_three_dataset_means(self):
        rows = [self._row(name, value) for name, value in zip(VALIDATION_SPLITS, (6.0, 12.0, 18.0), strict=True)
                for _ in range(256)]
        report = _summarize_validation(rows)
        self.assertTrue(report["complete_validation"])
        self.assertEqual(report["selection_score_m"], 12.0)
        self.assertEqual(report["aggregate_metrics"], {"camera_localization_m_mean": 12.0, "dense_georegistration_m_mean": 24.0})
        rows[0]["camera_count"] = 15
        self.assertIsNone(_summarize_validation(rows)["selection_score_m"])

    def test_validation_renders_48_selected_sequences_while_scoring_all_768(self):
        selection = select_figure_sequences(seed=42, limit_per_dataset=None)
        self.assertEqual(selection, select_figure_sequences(seed=42, limit_per_dataset=None))
        self.assertNotEqual(selection, select_figure_sequences(seed=43, limit_per_dataset=None))
        self.assertEqual({name: len(set(ids)) for name, ids in selection.items()}, dict.fromkeys(VALIDATION_SPLITS, 16))

        side, views = 112, 16
        sample = EvaluationSample(
            ground=torch.rand(1, views, 3, side, side), satellite=torch.rand(1, 3, side, side),
            world_to_camera_m=torch.eye(4)[:3].expand(1, views, 3, 4),
            world_points_m=torch.zeros(1, views, side, side, 3), depth_valid=torch.ones(1, views, side, side, dtype=torch.bool),
            annotated_camera_xy_m=torch.zeros(1, views, 2), satellite_path="test.png",
        )

        class Model(torch.nn.Module):
            image_size = side

            def forward(self, ground, satellite, satellite_gsd=None):
                return SimpleNamespace(camera_uv=torch.full((1, views, 2), 0.6))

        roots = {dataset: Path(dataset) for dataset in VALIDATION_SPLITS}
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            render = partial(write_validation_figures, directory=directory, selection=selection)
            scores = self._row("unused", 1.0)
            scores.pop("dataset")
            with (patch("xvggt.evaluate.load_episode", return_value=sample),
                  patch("xvggt.evaluate.score_episode", return_value=scores) as scorer, redirect_stdout(StringIO())):
                rows, report = validate(Model(), roots, device="cpu", on_episode=render)
            check_validation_figures(directory, selection)
            pngs = sorted(directory.glob("*/*.png"))
            self.assertEqual(len(pngs), 96)
            self.assertEqual(scorer.call_count, 768)
            self.assertEqual(len(rows), 768)
            self.assertTrue(report["complete_validation"])
            overlay = next(path for path in pngs if path.name.endswith("_satellite_alignment.png"))
            with Image.open(overlay) as image:
                self.assertEqual(image.getpixel((55, 95)), (34, 197, 94))
                self.assertEqual(image.getpixel((66, 84)), (239, 68, 68))

    def test_evaluation_restores_mixed_module_modes_on_failure(self):
        model = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Identity()).train()
        model[1].eval()
        episode = self.episodes[0]

        def unavailable(*_):
            self.assertTrue(all(not module.training for module in model.modules()))
            raise FileNotFoundError("missing view")

        with patch("xvggt.evaluate.load_episode", side_effect=unavailable):
            with self.assertRaisesRegex(RuntimeError, f"{episode.dataset} {episode.sequence_id}.*missing view"):
                evaluate_episodes(model, (episode,), {episode.dataset: Path("fixtures")}, device="cpu")
        self.assertTrue(model.training and model[0].training)
        self.assertFalse(model[1].training)
