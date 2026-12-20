"""Hand-computed coverage, coordinate and signed-pose cases for public scoring."""

import unittest

import numpy as np
import torch

try:
    from xvggt.manifest import load_benchmark
    from xvggt.metrics import dense_map_metrics, relative_pose_metrics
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
